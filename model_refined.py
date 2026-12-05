# Problem 3 (OPTIONAL): edit this file only if you want to try a refinement.
# By default, this uses your own completed model.py. For a simple experiment,
# change model_refined_config.py (e.g., dropout or the number of layers).
# To change the architecture, you may copy your completed model.py here and
# import GPTConfig from model_refined_config instead of model_config.
# Optional advanced hooks: configure_optimizer(model, settings),
# learning_rate(step, settings). Preserve your required model.py.
from model import GPT, get_batch, causal_lm_loss, train_step, generate
from model_refined_config import GPTConfig
