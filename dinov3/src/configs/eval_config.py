from fvcore.common.config import CfgNode as CN

_eval_cfg = CN()
_eval_cfg.protocol: str = "classification"
_eval_cfg.run_soft_pass: bool = False
_eval_cfg.ks = [10, 20, 100, 200]
_eval_cfg.temperature: float = 0.07
_eval_cfg.query_chunk_size: int = 256
_eval_cfg.use_amp: bool = True
_eval_cfg.train_split: str = "train_noaug"
_eval_cfg.test_split: str = "test"
_eval_cfg.max_train_batches: int = -1
_eval_cfg.max_test_batches: int = -1
_eval_cfg.debug_compare_only: bool = False
