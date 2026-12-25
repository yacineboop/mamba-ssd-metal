import torch


class MasterAdamW:

    def __init__(self, named_parameters, *, lr, betas, eps, weight_decay):
        pairs = tuple(named_parameters)
        self.names = tuple(name for name, _ in pairs)
        self.parameters = tuple(parameter for _, parameter in pairs)
        if len(set(self.names)) != len(pairs) or len({id(p) for p in self.parameters}) != len(
            pairs
        ):
            raise ValueError("duplicate parameter name or tied alias in optimizer inputs")
        if any(
            p.dtype not in {torch.float32, torch.float16, torch.bfloat16} for p in self.parameters
        ):
            raise ValueError("FP32-master control requires FP32/FP16/BF16 model storage")
        self.masters = tuple(
            p if p.dtype == torch.float32 else torch.nn.Parameter(p.detach().float())
            for p in self.parameters
        )
        self.optimizer = torch.optim.AdamW(
            self.masters,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=False,
            maximize=False,
            foreach=False,
            capturable=False,
            differentiable=False,
            fused=False,
        )

    def zero_grad(self):
        for parameter in self.parameters:
            parameter.grad = None
        self.optimizer.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self):
        for parameter, master in zip(self.parameters, self.masters):
            if master is not parameter:
                master.grad = None if parameter.grad is None else parameter.grad.detach().float()
        self.optimizer.step()
        for parameter, master in zip(self.parameters, self.masters):
            if master is not parameter:
                parameter.copy_(master)

    def state_dict(self):
        return {
            "schema": "mamba2-fp32-master-adamw/v1",
            "names": list(self.names),
            "model_dtypes": [str(p.dtype) for p in self.parameters],
            "shapes": [list(p.shape) for p in self.parameters],
            "masters": [p.detach() for p in self.masters],
            "optimizer": self.optimizer.state_dict(),
        }

    def tensor_storage_estimate(self):
        native = sum(p.numel() * p.element_size() for p in self.parameters)
        extra = sum(
            master.numel() * master.element_size()
            for parameter, master in zip(self.parameters, self.masters)
            if master is not parameter
        )
        moments = 2 * sum(p.numel() * p.element_size() for p in self.masters)
        return {
            "parameter_count": sum(p.numel() for p in self.parameters),
            "unique_parameter_tensors": len(self.parameters),
            "native_parameters_bytes": native,
            "native_gradients_bytes": native,
            "extra_master_parameters_bytes": extra,
            "extra_master_gradients_bytes": extra,
            "adam_moments_bytes": moments,
            "tensor_payload_training_bytes": 2 * native + 2 * extra + moments,
            "cpu_step_scalars_bytes": 4 * len(self.parameters),
            "assumes_all_parameters_receive_dense_gradients": True,
            "excludes": ["activations", "logits", "temporaries", "allocator/runtime"],
        }

    @torch.no_grad()
    def load_state_dict(self, state):
        if (
            state["schema"] != "mamba2-fp32-master-adamw/v1"
            or state["names"] != list(self.names)
            or state["model_dtypes"] != [str(p.dtype) for p in self.parameters]
            or state["shapes"] != [list(p.shape) for p in self.parameters]
            or len(state["masters"]) != len(self.masters)
        ):
            raise ValueError("optimizer checkpoint parameter identity differs")
        if any(
            value.shape != master.shape or value.dtype != torch.float32
            for value, master in zip(state["masters"], self.masters)
        ):
            raise ValueError("optimizer checkpoint master shape/dtype differs")
        self.optimizer.load_state_dict(state["optimizer"])
        for parameter, master, value in zip(self.parameters, self.masters, state["masters"]):
            master.copy_(value)
            if master is not parameter:
                parameter.copy_(master)

