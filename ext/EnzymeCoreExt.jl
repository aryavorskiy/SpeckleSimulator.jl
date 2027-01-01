module EnzymeCoreExt

using SpeckleSimulator, EnzymeCore, FFTW, LinearAlgebra
using SpeckleSimulator: _fft_pass!
using EnzymeCore: Annotation, Const, Duplicated
using EnzymeCore.EnzymeRules: EnzymeRules, AugmentedReturn, FwdConfigWidth, RevConfigWidth,
    needs_primal, needs_shadow

# An FFT plan is a handle to a library object and carries no derivative: its shadow is the plan
# itself. This belongs in Enzyme or AbstractFFTs rather than here; remove it once either has it.
EnzymeRules.inactive_type(::Type{<:FFTW.AbstractFFTs.Plan}) = true

const ComplexArray = AbstractArray{<:Complex}

# The Fourier transform is differentiated by hand: Enzyme cannot see into the FFT library. The
# threaded loops need no rules here, ThreadTeams has its own.
function EnzymeRules.forward(config::FwdConfigWidth{1}, ::Const{typeof(_fft_pass!)}, ::Type,
        to::Annotation{<:ComplexArray}, plan::Annotation, from::Annotation{<:ComplexArray},
        center::Const{Bool}, inverse::Const{Bool})
    if !(to isa Const)
        # The transform is linear: the tangents go through the same pass
        if from isa Const
            fill!(to.dval, 0)
        else
            _fft_pass!(to.dval, plan.val, from.dval, center.val, inverse.val)
        end
    end
    _fft_pass!(to.val, plan.val, from.val, center.val, inverse.val)
    shadow = to isa Const ? to.val : to.dval
    return if needs_primal(config) && needs_shadow(config)
        Duplicated(to.val, shadow)
    elseif needs_shadow(config)
        shadow
    elseif needs_primal(config)
        to.val
    else
        nothing
    end
end

function EnzymeRules.augmented_primal(config::RevConfigWidth{1}, ::Const{typeof(_fft_pass!)}, ::Type,
        to::Annotation{<:ComplexArray}, plan::Annotation, from::Annotation{<:ComplexArray},
        center::Const{Bool}, inverse::Const{Bool})
    # Both arrays are restored on the reverse pass, so keep what this call overwrites
    tape = (copy(to.val), center.val ? copy(from.val) : nothing)
    _fft_pass!(to.val, plan.val, from.val, center.val, inverse.val)
    return AugmentedReturn(needs_primal(config) ? to.val : nothing,
        needs_shadow(config) ? (to isa Const ? to.val : to.dval) : nothing, tape)
end

function EnzymeRules.reverse(::RevConfigWidth{1}, ::Const{typeof(_fft_pass!)}, ::Type, tape,
        to::Annotation{<:ComplexArray}, plan::Annotation, from::Annotation{<:ComplexArray},
        center::Const{Bool}, inverse::Const{Bool})
    p = inverse.val ? inv(plan.val) : plan.val
    t, f = to.val, from.val
    if to isa Const
    elseif from isa Const
        fill!(to.dval, 0)
    else
        # Both transforms are symmetric matrices, so the adjoint is `p' * x == conj(p * conj(x))`
        # and needs no second plan. The primal arrays serve as scratch until they are restored,
        # and the plan is applied to the same pair of arrays as in the forward pass.
        dto, dfrom = to.dval, from.dval
        if center.val
            # Forward: `from = p * ifftshift(from)`, `to = fftshift(from)`
            ifftshift!(t, dto, (1, 2))
            t .= conj.(t .+ dfrom)
            mul!(f, p, t)
            fftshift!(dfrom, f, (1, 2))
            conj!(dfrom)
        else
            # Forward: `to = p * from`; `from` is kept in `dto` while it holds the input
            t .= conj.(dto)
            copyto!(dto, f)
            copyto!(f, t)
            mul!(t, p, f)
            dfrom .+= conj.(t)
            copyto!(f, dto)
        end
        fill!(dto, 0)
    end
    center.val && copyto!(f, tape[2])
    copyto!(t, tape[1])
    return (nothing, nothing, nothing, nothing, nothing)
end

end # module EnzymeCoreExt
