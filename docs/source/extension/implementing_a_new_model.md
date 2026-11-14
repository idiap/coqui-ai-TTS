# Implementing new models

1. Implement layers.

    You can either implement the layers under `TTS/tts/layers/new_model.py` or in the model file `TTS/tts/models/new_model.py`.
    You can also reuse layers already implemented.

2. Test layers.

    We keep tests under `tests` folder. You can add `tts` layers tests under `tts_tests` folder.
    Basic tests are checking input-output tensor shapes and output values for a given input. Consider testing extreme cases that are more likely to cause problems like `zero` tensors.

3. Implement a loss function.

    We keep loss functions under `TTS/tts/layers/losses.py`. You can also mix-and-match implemented loss functions as you like.

   A loss function returns a dictionary in a format ```{’loss’: loss, ‘loss1’:loss1 ...}``` and the dictionary must at least define the `loss` key which is the actual value used by the optimizer. All the items in the dictionary are automatically logged on the terminal and the Tensorboard.

4. Test the loss function.

    As we do for the layers, you need to test the loss functions too. You need to check input/output tensor shapes,
    expected output values for a given input tensor. For instance, certain loss functions have upper and lower limits and
    it is a wise practice to test with the inputs that should produce these limits.

5. Implement `MyModel`.

    In 🐸TTS, a model class is a self-sufficient implementation of a model directing all the interactions with the other
    components. It is enough to implement the API provided by the
    {py:class}`~TTS.model.BaseTrainerModel` class to comply.

    A model interacts with the [Trainer
    API](https://github.com/idiap/coqui-ai-Trainer) for training, and the
    {py:class}`~TTS.utils.synthesizer.Synthesizer` API for inference and
    testing.

    A 🐸TTS model must return a dictionary by the `forward()` and `inference()` functions. This dictionary must `model_outputs` key that is considered as the main model output by the `Trainer` and {py:class}`~TTS.utils.synthesizer.Synthesizer`.

    You can place your `tts` model implementation under `TTS/tts/models/new_model.py` then inherit and implement {py:class}`~TTS.tts.models.base_tts.BaseTTS`.

    Models are looked up by name: the `model` field of your config must match
    the module file name, and the class name must be its CamelCase version.
    For example, `model="new_model"` loads the class `NewModel` from
    `TTS/tts/models/new_model.py`.

    There is also the `callback` interface by which you can manipulate both the model and the `Trainer` states. Callbacks give you
    an infinite flexibility to add custom behaviours for your model and training routines.

    For more details, see {py:class}`~TTS.tts.models.base_tts.BaseTTS`
    and [`trainer.callbacks`](https://github.com/idiap/coqui-ai-Trainer/blob/main/trainer/callbacks.py).

6. Optionally, define `MyModelArgs`.

    `MyModelArgs` is a 👨‍✈️Coqpit class that sets all the class arguments of the `MyModel`. `MyModelArgs` must have
    all the fields necessary to instantiate the `MyModel`. However, for training, you need to pass `MyModelConfig` to
    the model, which would contain `MyModelArgs` in a `model_args` field.

7. Test `MyModel`.

    As the layers and the loss functions, it is recommended to test your model. One smart way for testing is that you
    create two models with the exact same weights. Then we run a training loop with one of these models and
    compare the weights with the other model. All the weights need to be different in a passing test. Otherwise, it
    is likely that a part of the model is malfunctioning or not even attached to the model's computational graph.

8. Define `MyModelConfig`.

    Place `MyModelConfig` file under `TTS/tts/configs/`. It is enough to
    inherit the {py:class}`~TTS.tts.configs.shared_configs.BaseTTSConfig` to
    make your config compatible with the `Trainer`. You should also include
    `MyModelArgs` as a field if defined. The rest of the fields should define
    the model specific values and parameters.

9. Optionally, make pre-trained models available.

    Pre-trained models are listed in
    [`TTS/.models.json`](https://github.com/idiap/coqui-ai-TTS/tree/dev/TTS/.models.json)
    and loaded with `ModelManager().load_model()`. A
    model in Coqui format (a `config.json` plus checkpoint) needs no extra
    code: it is loaded with
    {py:meth}`~TTS.model.BaseTrainerModel.from_pretrained` of the model class
    named in its config. Override `from_pretrained()` if your model needs to
    load differently, e.g. from multiple checkpoint files in a directory.

    To use checkpoints released in another format without converting them
    first, add a class method that loads them, e.g. `from_original()`, and
    name the class and method in the model's `.models.json` entry. The method
    is called with the directory containing the downloaded files:

    ```json
    "my_model": {
        "description": "My model, trained on ...",
        "repo_id": "my-org/my-model",
        "model_class": "TTS.tts.models.my_model.MyModel",
        "loader": "from_original",
        "default_vocoder": null
    }
    ```

10. Write Docstrings.

    We love you more when you document your code. ❤️


## Template 🐸TTS Model implementation

You can start implementing your model by copying the following base class.

```python
from typing import Any

import torch
from torch import nn
from trainer.logging.base_dash_logger import BaseDashboardLogger

from TTS.tts.configs.shared_configs import BaseTTSConfig
from TTS.tts.models.base_tts import BaseTTS


class MyModel(BaseTTS):
    """
    Notes on input/output tensor shapes:
        Any input or output tensor of the model must be shaped as

        - 3D tensors `batch x time x channels`
        - 2D tensors `batch x channels`
        - 1D tensors `batch x 1`
    """

    def __init__(self, config: BaseTTSConfig):
        super().__init__(config)
        # Define your layers here, e.g. based on `self.args` (your `MyModelArgs`).

    def forward(self, input: torch.Tensor, *args, aux_input: dict[str, Any] | None = None, **kwargs) -> dict[str, Any]:
        """Forward pass for the model mainly used in training.

        You can be flexible here and use different number of arguments and argument names since it is intended to be
        used by `train_step()` without exposing it out of the model.

        Args:
            input: Input tensor.
            aux_input: Auxiliary model inputs like embeddings, durations or any other sorts of inputs.

        Returns:
            Model outputs. Main model output must be named as "model_outputs".
        """
        outputs_dict = {"model_outputs": None}
        ...
        return outputs_dict

    def inference(self, input: torch.Tensor, aux_input: dict[str, Any] | None = None) -> dict[str, Any]:
        """Forward pass for inference.

        Args:
            input: Input tensor.
            aux_input: Auxiliary inputs like speaker embeddings, durations etc.

        Returns:
            Model outputs. Main model output must be named as "model_outputs".
        """
        outputs_dict = {"model_outputs": None}
        ...
        return outputs_dict

    def train_step(self, batch: dict[str, Any], criterion: nn.Module) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        """Perform a single training step. Run the model forward pass and compute losses.

        Args:
            batch: Input tensors.
            criterion: Loss layer designed for the model.

        Returns:
            Model outputs and computed losses.
        """
        outputs_dict = {}
        loss_dict = {}  # this returns from the criterion
        ...
        return outputs_dict, loss_dict

    def train_log(
        self, batch: dict[str, Any], outputs: dict[str, Any], logger: BaseDashboardLogger, steps: int
    ) -> None:
        """Create visualizations and waveform examples for training.

        For example, here you can plot spectrograms and generate sample waveforms from these spectrograms to
        be projected onto Tensorboard.

        Args:
            batch: Model inputs used at the previous training step.
            outputs: Model outputs generated at the previous training step.
            logger: Dashboard logger to send the figures and audio to.
            steps: Current training step.
        """
        ...

    def eval_step(self, batch: dict[str, Any], criterion: nn.Module) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        """Perform a single evaluation step. Run the model forward pass and compute losses.

        In most cases, you can call `train_step()` with no changes.
        """
        return self.train_step(batch, criterion)

    def eval_log(self, batch: dict[str, Any], outputs: dict[str, Any], logger: BaseDashboardLogger, steps: int) -> None:
        """The same as `train_log()`."""
        ...

    def get_optimizer(self) -> torch.optim.Optimizer | list[torch.optim.Optimizer]:
        """Set up and return optimizer(s)."""
        ...

    def get_lr(self) -> float | list[float]:
        """Return the model's initial learning rate(s)."""
        ...

    def get_scheduler(self, optimizer: torch.optim.Optimizer | list[torch.optim.Optimizer]):
        """Set up and return learning rate scheduler(s)."""
        ...

    def get_criterion(self) -> nn.Module | list[nn.Module]:
        """Return the loss layer(s)."""
        ...

    def format_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Convert the raw batch from the data loader into model inputs."""
        ...
```
