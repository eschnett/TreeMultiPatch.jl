# `sin` and `cos` of a dual number through TreeMultiPatch's own
# `sincos_local` of its value, so that ForwardDiff differentiates the
# annulus's map over any number type, MultiFloats' included, which
# ForwardDiff's own rule would hand to a `sin` MultiFloats does not have.
module TreeMultiPatchForwardDiffExt

using ForwardDiff: Dual, partials, value
import TreeMultiPatch: sincos_local, expm1_local

function sincos_local(d::Dual{T}) where {T}
    s, c = sincos_local(value(d))
    return Dual{T}(s, c * partials(d)), Dual{T}(c, -s * partials(d))
end

# `e^x - 1` of a dual number likewise, through `expm1_local` of its value:
# the graded radius of the thirteen-patch ball's outer shells needs it.
function expm1_local(d::Dual{T}) where {T}
    v = value(d)
    return Dual{T}(expm1_local(v), exp(v) * partials(d))
end

end # module TreeMultiPatchForwardDiffExt
