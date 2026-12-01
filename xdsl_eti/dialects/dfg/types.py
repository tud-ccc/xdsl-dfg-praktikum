from __future__ import annotations

from xdsl.ir import Attribute, ParametrizedAttribute, TypeAttribute
from xdsl.irdl import irdl_attr_definition, param_def


class _DFGType(ParametrizedAttribute, TypeAttribute):
    def __init__(self, element_type: Attribute):
        super().__init__(element_type)

    def get_element_type(self) -> Attribute:
        return self.element_type  # pyright: ignore


@irdl_attr_definition
class InputType(_DFGType):
    name = "dfg.input"
    element_type: TypeAttribute = param_def()


@irdl_attr_definition
class OutputType(_DFGType):
    name = "dfg.output"
    element_type: TypeAttribute = param_def()
