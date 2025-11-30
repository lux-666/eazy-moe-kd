"""
Models 模块初始化
"""

from .resnet_teacher import ResNetTeacher, create_teacher
from .resnet_dense_student import ResNetDenseStudent, create_dense_student
from .moe_head import MoEHead, MoEHeadV2, Expert, Router, create_moe_head
from .moe_resnet_student import MoEResNetStudent, create_moe_student

__all__ = [
    # Teacher
    'ResNetTeacher', 'create_teacher',
    # Dense Student
    'ResNetDenseStudent', 'create_dense_student',
    # MoE Head
    'MoEHead', 'MoEHeadV2', 'Expert', 'Router', 'create_moe_head',
    # MoE Student
    'MoEResNetStudent', 'create_moe_student'
]
