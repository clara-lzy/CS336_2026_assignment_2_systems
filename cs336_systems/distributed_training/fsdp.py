import warnings
warnings.filterwarnings(
    "ignore",
    message="Full backward hook is firing when gradients are computed with respect to module outputs since no inputs require gradients.*",
    category=UserWarning,
)
import torch
from jaxtyping import Float
from einops import einsum
import torch.nn as nn
from torch.nn import ModuleList
import torch.distributed as dist
import types


class FSDP(nn.Module):
    def __init__(self, module: torch.nn.Module, compute_dtype: torch.dtype | None = None, test_mode: bool = False):
        super().__init__()

        if test_mode:
            from cs336_basics.model import Embedding, Linear, RMSNorm
        else:
            from cs336_basics.transformer.linear import Linear
            from cs336_basics.transformer.embedding import Embedding
            from cs336_basics.transformer.rmsnorm import RMSNorm
        self.Embedding = Embedding
        self.Linear = Linear
        self.RMSNorm = RMSNorm

        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()

        self.compute_dtype = (
            compute_dtype if compute_dtype is not None else torch.float32
        )
        self.storage_dtype = torch.float32

        # Initialize the module and broadcast parameters from rank 0 to all other ranks
        self.module = module
        for param in self.module.parameters():
            dist.broadcast(param.data, src=0)
        self.device = next(self.module.parameters()).device

        # Process the parameters of the module to shard them and register hooks for forward and backward passes
        self.num_layers = self.process_params() # Note: Embedding and final Linear layers are considered as separate layers. Other layers are transformer blocks.

        self.all_gather_outputs={}
        self.communi_events = {} # Store the communication events for each layer

        self.list_grad_works = [] # Store the gradient communication work handles for each parameter
        self.params_grad_order = []

        # Set up CUDA streams for computation and communication
        self.compute_stream = torch.cuda.current_stream(self.device)
        self.communi_stream = torch.cuda.Stream(
            device=self.device
        )

        self.layerindex_to_lowerprecision_sharded_param_data_list= {}
    
    def forward(self, *inputs, **kwargs): 
        if self.all_gather_outputs or self.communi_events:
            self.all_gather_outputs.clear()
            self.communi_events.clear()

        if self.list_grad_works or self.params_grad_order:
            self.list_grad_works.clear()
            self.params_grad_order.clear()

        if not self.layerindex_to_lowerprecision_sharded_param_data_list:
            for index, sharded_param_data_list in self.layerindex_to_sharded_param_data_list.items():
                lowerprecision_sharded_param_data_list = []
                for sharded_param_data in sharded_param_data_list:
                    lowerprecision_sharded_param_data_list.append(sharded_param_data.to(dtype=self.compute_dtype))
                self.layerindex_to_lowerprecision_sharded_param_data_list[index] = lowerprecision_sharded_param_data_list
            
        return self.module(*inputs, **kwargs)
    
    def finish_gradient_synchronization(self, save_lowerprecision_gradients=False): 
        self.layerindex_to_lowerprecision_sharded_param_data_list.clear()

        for work, param in zip(self.list_grad_works, self.params_grad_order):
            work.wait()
            if not save_lowerprecision_gradients:
                param.grad.data = param.grad.data.to(dtype=self.storage_dtype)
            param.grad.data.div_(self.world_size)

        self.list_grad_works.clear()
        self.params_grad_order.clear()

    def process_params(self):
        self.layerindex_to_sharded_param_data_list = {} # Store the sharded parameter data for each layer index
        self.layerindex_to_ELparam_list = {} # Store the original parameter objects for each layer index
        self.layerindex_to_module = {} # Store the module corresponding to each layer index
        self.module_to_layerindex = {} # Store the layer index corresponding to each module

        def hook_register_layer(module, layerindex):
            self.module_to_layerindex[module] = layerindex
            self.layerindex_to_module[layerindex] = module

            forward_pre_hook, forward_hook, backward_pre_hook, backward_hook = self.hook(layerindex)
            module.register_forward_pre_hook(forward_pre_hook)
            module.register_forward_hook(forward_hook)
            module.register_full_backward_pre_hook(backward_pre_hook)  
            module.register_full_backward_hook(backward_hook)

        def shard_register_param(module):
            param = [param for param in module.parameters()][0]

            if isinstance(module, (self.Embedding, self.Linear)):

                # Substitute the forward method of the Linear module with a custom forward method.
                # Ensure that the full weight tensor can be released by implementing a custom autograd function for the Linear module.
                if isinstance(module, self.Linear):
                    module.forward = types.MethodType(sharded_linear_forward, module)
                
                sharded_shape = param.shape[0] // self.world_size # Require that the first dimension is divisible by world_size
                param.data = param.data[
                    self.rank*sharded_shape:(self.rank+1)*sharded_shape
                ].clone().to(dtype=self.storage_dtype)
                LN = False

            elif isinstance(module, self.RMSNorm):          
                param.data = param.data.to(device=self.device,dtype=self.storage_dtype)
                LN = True

            def gradients_communication_hook(param,LN=LN):
                self.gradients_communication_hook(param,LN)

            param.register_post_accumulate_grad_hook(gradients_communication_hook)
            return param

        layerindex = 0
        for submodule in self.module.children():

            if isinstance(submodule, (self.Embedding, self.Linear)):
                hook_register_layer(submodule, layerindex)
                param = shard_register_param(submodule)
                self.layerindex_to_sharded_param_data_list[layerindex] = [param.data]
                self.layerindex_to_ELparam_list[layerindex] = [param]
                layerindex += 1

            elif isinstance(submodule, ModuleList):
                for subsubmodule in submodule.children():
                    hook_register_layer(subsubmodule, layerindex)

                    self.layerindex_to_sharded_param_data_list[layerindex] = []
                    self.layerindex_to_ELparam_list[layerindex] = []
                    for sub3module in subsubmodule.modules():
                        if isinstance(sub3module,(self.Linear,self.RMSNorm)):
                            param = shard_register_param(sub3module)

                            if isinstance(sub3module, self.Linear):
                                self.layerindex_to_sharded_param_data_list[layerindex].append(param.data)
                                self.layerindex_to_ELparam_list[layerindex].append(param)
                    layerindex += 1          
           
            elif isinstance(submodule, self.RMSNorm):
                shard_register_param(submodule)

        return layerindex

    def hook(self,layerindex):
        def forward_pre_hook(module, inputs, layerindex=layerindex):
            if layerindex==0:
                self.all_gather_weights(layerindex, pass_type="forward")
            if layerindex + 1 < self.num_layers:
                self.all_gather_weights(layerindex + 1, pass_type="forward")
            for event in self.communi_events[layerindex]:
                self.compute_stream.wait_event(event)
            del self.communi_events[layerindex]

        def forward_hook(module, inputs, output, layerindex=layerindex):
            for sharded_param_data,param in zip(self.layerindex_to_sharded_param_data_list[layerindex], self.layerindex_to_ELparam_list[layerindex]):
                param.data = sharded_param_data

        def backward_pre_hook(module, grad_output, layerindex=layerindex):
            if layerindex == self.num_layers - 1:
                self.all_gather_weights(layerindex, pass_type="backward")
            if layerindex - 1 >= 0:
                self.all_gather_weights(layerindex - 1, pass_type="backward")
            for event in self.communi_events[layerindex]:
                self.compute_stream.wait_event(event)
            del self.communi_events[layerindex]

        def backward_hook(module, grad_input, grad_output, layerindex=layerindex):
            for sharded_param_data, param in zip(self.layerindex_to_sharded_param_data_list[layerindex], self.layerindex_to_ELparam_list[layerindex]):
                param.data = sharded_param_data

        return forward_pre_hook, forward_hook, backward_pre_hook, backward_hook
                    
    def gradients_communication_hook(self, param, LN=False): # LN indicates whether the parameter belongs to a LayerNorm layer (RMSNorm in this case)
        if LN:
            torch.cuda.set_stream(self.communi_stream)
            grad_work = dist.all_reduce(param.grad.data, async_op=True)
            torch.cuda.set_stream(self.compute_stream)
        else:
            full_grad_tensor = param.grad.data

            param.grad.data = torch.empty(
                (full_grad_tensor.shape[0]//self.world_size, full_grad_tensor.shape[1]),
                device=self.device,
                dtype=full_grad_tensor.dtype,
            )
            
            torch.cuda.set_stream(self.communi_stream)
            grad_work = dist.reduce_scatter_tensor(
                param.grad.data,
                full_grad_tensor,
                async_op=True,
            )
            torch.cuda.set_stream(self.compute_stream)

        self.list_grad_works.append(grad_work)
        self.params_grad_order.append(param)
            
    def all_gather_weights(self, layerindex, pass_type=None, params_collection=False):
        if params_collection == False:
            dtype = self.compute_dtype  
            lowerprecision_paramdata_list = self.layerindex_to_lowerprecision_sharded_param_data_list[layerindex] # Get the list of lower precision sharded parameter data for the specified layer index
        else:
            # Retrieve the original precision parameter data for the parameters collection.(Here used for testing purposes to generate the full module state dictionary.)
            lowerprecision_paramdata_list = self.layerindex_to_sharded_param_data_list[layerindex]
            dtype = self.storage_dtype

        ELparam_list = self.layerindex_to_ELparam_list[layerindex] # Get the list of original parameter objects for the specified layer index
        
        if layerindex==0 or layerindex==self.num_layers-1:
            layer_outputs = [None] * len(ELparam_list)
            save_outputs = False
            transformer_block = False
        else:
            if layerindex in self.all_gather_outputs:
                layer_outputs = self.all_gather_outputs[layerindex]
                del self.all_gather_outputs[layerindex]
                save_outputs = False
            else:
                layer_outputs = [None] * len(ELparam_list)
                save_outputs = True
            transformer_block = True

        # All-gather the sharded parameters from all ranks into the original parameter objects
        layer_communi_events = []
        for paramindex, param, lowerprecision_paramdata, output in zip(range(len(ELparam_list)), ELparam_list, lowerprecision_paramdata_list, layer_outputs):
            sharded_p = lowerprecision_paramdata

            if output is None:
                output = torch.empty(
                    self.world_size*param.shape[0],
                    param.shape[1],
                    device=self.device,
                    dtype=dtype,
                )
            param.data = output

            torch.cuda.set_stream(self.communi_stream)
            dist.all_gather_into_tensor(
                param.data,
                sharded_p,
                async_op=False,
            )
            event = torch.cuda.Event()
            event.record(self.communi_stream)
            torch.cuda.set_stream(self.compute_stream)  

            layer_communi_events.append(event)
            if save_outputs:
                layer_outputs[paramindex] = output

        self.communi_events[layerindex] = layer_communi_events

        # Allocate the tensors for the next layer's full weights if the current layer and the next layer are transformer blocks.
        if transformer_block:
            if pass_type == "forward" and layerindex + 2 < self.num_layers-1:
                self.all_gather_outputs[layerindex + 2] = layer_outputs
            elif pass_type == "backward" and layerindex - 2 > 0:
                self.all_gather_outputs[layerindex - 2] = layer_outputs

    def generate_full_module_state_dict(self)-> dict[str, torch.Tensor]:
        # Generate a state dictionary containing the full weights of the module by gathering the sharded weights from all ranks.
        # This function is used for testing purposes.

        params_dict = {}
        for index in range(self.num_layers):
            self.all_gather_weights(index,params_collection=True)
            for event in self.communi_events[index]:
                self.compute_stream.wait_event(event)
        self.communi_events.clear()

        for name, param in self.module.named_parameters():
            params_dict[name] = param.data

        for index in range(self.num_layers):
            for sharded_param_data, param in zip(self.layerindex_to_sharded_param_data_list[index], self.layerindex_to_ELparam_list[index]):
                    param.data = sharded_param_data
        return params_dict
    

def sharded_linear_forward(
    self,
    input: Float[torch.Tensor, "... in_features"], # pyright: ignore
) -> Float[torch.Tensor, "... out_features"]: # pyright: ignore
    return ShardedLinearFunction.apply(self.weight, input)


class ShardedLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        weight: Float[torch.Tensor, "out_features in_features"], # pyright: ignore
        input: Float[torch.Tensor, "... in_features"], # pyright: ignore
    ) -> Float[torch.Tensor, "... out_features"]: # pyright: ignore
        ctx.save_for_backward(input)
        ctx.weight = weight

        return einsum(
            input, weight.to(dtype=input.dtype),
            "... in_features, out_features in_features -> ... out_features", 
        )
    
    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        dO: Float[torch.Tensor, "... out_features"], # pyright: ignore
    ) -> tuple[
        Float[torch.Tensor, "out_features in_features"], # pyright: ignore
        Float[torch.Tensor, "... in_features"], # pyright: ignore
    ]:
        input = ctx.saved_tensors[0]
        weight = ctx.weight

        dI = einsum(
            dO, weight.data.to(dtype=dO.dtype),
            "... out_features, out_features in_features -> ... in_features", 
        )

        dW = einsum(
            input, dO,
            "... in_features, ... out_features -> out_features in_features", 
        )
        return dW, dI