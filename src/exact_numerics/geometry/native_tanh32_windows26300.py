"""Admission of the identical reviewed instructions and table on the separately checked OS build."""
from .native_tanh32_contract import Reader as OriginalReader

class Reader(OriginalReader):
    binding_sha = '9548bdd88d73267b7a6ce339fb642698b5b461a9808176d9203376f336d53fd4'
