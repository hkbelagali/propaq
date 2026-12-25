"""
Types used by the Propaq xDSL dialect.
"""

from xdsl.dialects.builtin import ComplexType, Float64Type, IntegerType, Signedness
from xdsl.ir import ParametrizedAttribute, TypeAttribute
from xdsl.irdl import irdl_attr_definition


@irdl_attr_definition
class BitsType(ParametrizedAttribute, TypeAttribute):
    """
    Width-carrying bit mask (width is represented by the runtime value).
    """

    name = "propaq.bits"


@irdl_attr_definition
class TermType(ParametrizedAttribute, TypeAttribute):
    """
    An operator term with a width parameter supplied by the compiled module.
    """

    name = "propaq.term"


@irdl_attr_definition
class ExpansionType(ParametrizedAttribute, TypeAttribute):
    """
    A finite linear combination of operator terms.
    """

    name = "propaq.expansion"


@irdl_attr_definition
class PolicyModelType(ParametrizedAttribute, TypeAttribute):
    """
    The read-only parameters and owned counters of a bound policy.
    """

    name = "propaq.policy_model"


@irdl_attr_definition
class PolicyTermType(ParametrizedAttribute, TypeAttribute):
    """
    A policy term and its circuit layer.
    """

    name = "propaq.policy_term"


POLICY_MODEL = PolicyModelType()
POLICY_TERM = PolicyTermType()
UINT = IntegerType(64, Signedness.UNSIGNED)

BITS = BitsType()
TERM = TermType()
EXPANSION = ExpansionType()
INT = IntegerType(64)
REAL = Float64Type()
COMPLEX = ComplexType(REAL)
BOOL = IntegerType(1)
