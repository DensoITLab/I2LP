from typing import Tuple
from fvcore.common.config import CfgNode as CN

_bitselection_cfg = CN()
# _bitselection_cfg.integrated_PTQ: bool = False # integrated PTQ
_bitselection_cfg.dataset_augmentation: bool = False # dataset augment for bitselection
_bitselection_cfg.target_class_bit_selection: Tuple[str] = ('QModule',)
_bitselection_cfg.resource_bit: int = 4 # resource bit
_bitselection_cfg.first_layer_resource_bit: int = 4 # fixed first layer bit
_bitselection_cfg.last_layer_resource_bit: int = 4 # fixed last layer bit
_bitselection_cfg.resource_constraint: int = None # resource constraint
_bitselection_cfg.resource_method: str = 'BOPs' # resource method BOPs/memory
_bitselection_cfg.init_bit: int = 8 # initial bit
_bitselection_cfg.block_size: int = 1 # block size
_bitselection_cfg.search_method_first_epoch: str = 'global' # local search method global/local/gradation
_bitselection_cfg.search_method: str = 'global' # local search method global/local/gradation
_bitselection_cfg.selection_metric: str = 'loss' # loss/proxy_knn
_bitselection_cfg.proxy_knn_ref_size: int = 512
_bitselection_cfg.proxy_knn_query_size: int = 64
_bitselection_cfg.proxy_knn_k: int = 10
_bitselection_cfg.sweep_list_first_epoch: list = [] # list of sweep size for first epoch
_bitselection_cfg.sweep_list: list = [] # list of sweep size
_bitselection_cfg.local_size_radius: int = 1 # local search size radius
_bitselection_cfg.max_epochs_for_bit_selection: int = 10
_bitselection_cfg.max_epochs_for_scale_init: int = 10 # max epochs for scale initialization after bitselection
_bitselection_cfg.use_calib_size_for_candidates: bool = False
_bitselection_cfg.stepsize_init_batch_size: int = 0  # Zero uses the loader's batch size.
_bitselection_cfg.stepsize_init_num_batches_mode: str = 'same'  # same, half or quarter of model.init_num
_bitselection_cfg.eval_during_search: bool = False
_bitselection_cfg.skip_test_eval_after_bit_selection: bool = False  # Skip candidate and reapplied-scale checks.
_bitselection_cfg.check_train_loss: bool = False # select bitset by best train_check loss
_bitselection_cfg.update_scale: bool = False # update scale in bitselection
_bitselection_cfg.subsequent_update: bool = False # subsequent update scale in bitselection
_bitselection_cfg.recloss_opt: bool = False # optimize recloss in bitselection
_bitselection_cfg.recloss_opt_first_epoch: bool = False # optimize recloss in bitselection at first epoch
_bitselection_cfg.subsequent_update_for_rec: bool = True # subsequent Qdrop in recloss optimization during bitselection
_bitselection_cfg.niter_in_recloss_opt: int = 200 # number of iterations in recloss optimization
_bitselection_cfg.niter_in_recloss_opt_first_epoch: int = 200 # number of iterations in recloss optimization
_bitselection_cfg.scale_bias_save_path: str = './scale_bias_files/' # scale bias save path
_bitselection_cfg.model_name: str = None # model name

_bitselection_cfg.epsilon: float = 0.0 # epsilon for delta_q calculation

_bitselection_cfg.var_x: bool = True # variable x
_bitselection_cfg.var_w: bool = True # variable w

# Keep these flags off. The first and last layers can only be fixed at init_bit.
_bitselection_cfg.w_fix_first_last_layer: bool =False # fix first and last layer
_bitselection_cfg.x_fix_first_last_layer: bool =False # fix first and last layer
_bitselection_cfg.fix_first_layer_in_bit_selection: bool = False # exclude first layer from bit selection targets
_bitselection_cfg.fix_last_layer_in_bit_selection: bool = False # exclude last layer from bit selection targets

# Early stopping for bit selection
_bitselection_cfg.early_stopping: bool = True # early stopping
_bitselection_cfg.patience: int = 10 # early stopping patience
_bitselection_cfg.eps: float = 0 # early stopping epsilon

# Momentum for bit selection
_bitselection_cfg.mu_momentum: float = 0.0 # Set to zero to disable momentum.

# Set the budget from per-layer bit widths, e.g. [8, 4, ..., 4, 8].
_bitselection_cfg.custom_resource: list = None # custom resource

# Run PTQ with a custom bit allocation.
_bitselection_cfg.set_bit_comb: list = None

# Candidate bit widths
_bitselection_cfg.step_resource: bool = False # step resource
_bitselection_cfg.bit_list: list = [2,3,4,5,6,7,8] # bit list
_bitselection_cfg.bit_list_for_last_layer: list = [2,3,4,5,6,7,8] # bit list for last layer
_bitselection_cfg.num_update_blocks: int = 5 # Layers searched per epoch with random_block
_bitselection_cfg.mip_num_update_blocks: int = 5 # Layers in each local MIP. Use None for the full MIP.

# QDrop during reconstruction loss optimization
_bitselection_cfg.Qdrop_prob_in_recloss_opt: float = 0.0 # Qdrop probability in recloss optimization

_bitselection_cfg.RepQreparam: bool = False # RepQ reparameterization
