"""
LoopSE: 基于结构熵与超分辨率算法的 Hi-C 染色质环（Loop）精准识别系统
"""
from .utils.logger_setup import setup_logger
from .service.struct_entropy_service import StructEntropyService
from .service.tensor_service import TensorService
from .service.manifold_service import ManifoldService
from .service.validation_service import ValidationService
from .service.pipeline_service import PipelineService
from .repository.hic_repository import HiCRepository
from .repository.run_artifact_repository import RunArtifactRepository
from .repository.run_record_repository import RunRecordRepository
from .schema.pipeline_schema import PipelineExecutionRequest, PipelineExecutionResult

__version__ = "5.0.0"

# 初始化全局日志
setup_logger(name="loopse")
