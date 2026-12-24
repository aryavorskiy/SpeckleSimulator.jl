import Adapt: adapt, adapt_structure

struct BilinearInterpolator{IT,VT}
    ix::IT
    iy::IT
    ixp1::IT
    iyp1::IT
    tx::VT
    ty::VT
    can_copy::Bool
end
function BilinearScale(to::AbstractArray, scale::Real, sz=(size(to, 1), size(to, 2)),
        offset::NTuple{2,Real}=(0, 0))
    nx, ny = sz
    sx = range((-nx ÷ 2 - offset[1]) / scale + nx ÷ 2 + 1, step=1/scale, length=nx)
    sy = range((-ny ÷ 2 - offset[2]) / scale + ny ÷ 2 + 1, step=1/scale, length=ny)
    ix = copy!(similar(to, Int, nx), clamp.(floor.(Int, sx), 1, nx))
    iy = copy!(similar(to, Int, ny), clamp.(floor.(Int, sy), 1, ny))
    ixp1 = copy!(similar(to, Int, nx), clamp.(ceil.(Int, sx), 1, nx))
    iyp1 = copy!(similar(to, Int, ny), clamp.(ceil.(Int, sy), 1, ny))
    tx = real(oftype(vec(to), sx) .- ix)
    ty = real(oftype(vec(to), sy) .- iy)
    return BilinearInterpolator(ix, iy, ixp1, iyp1, tx, ty, scale ≈ 1 && all(isinteger, offset))
end
function BilinearShift(to::AbstractArray, offset::NTuple{2,<:Real}, sz=size(to)[1:2])
    nx, ny = sz
    ix = range(floor(Int, 1 + offset[1]), length=nx)
    iy = range(floor(Int, 1 + offset[2]), length=ny)
    ixp1 = range(ceil(Int, 1 + offset[1]), length=nx)
    iyp1 = range(ceil(Int, 1 + offset[2]), length=ny)
    tx = convert(real(eltype(to)), offset[1] - floor(offset[1]))
    ty = convert(real(eltype(to)), offset[2] - floor(offset[2]))
    return BilinearInterpolator(ix, iy, ixp1, iyp1, tx, ty, all(isinteger, offset))
end
adapt_structure(to, interp::BilinearInterpolator) = BilinearInterpolator(
    adapt(to, interp.ix), adapt(to, interp.iy), adapt(to, interp.ixp1), adapt(to, interp.iyp1),
    adapt(to, interp.tx), adapt(to, interp.ty), interp.can_copy)

@inline _copy_kernel!(to, from, ix, iy, α, β, g, h, u) = @views @inbounds @. to = u(α * g(h(from[ix, iy, :])), β * to)
@inline _interp_kernel!(to, from, ix, iy, ixp1, iyp1, tx, ty, α, β, g, h, u) = @views @inbounds @. to = u(α * g(
    (1 - tx) * (1 - ty) * h(from[ix, iy, :]) +
    tx * (1 - ty) * h(from[ixp1, iy, :]) +
    (1 - tx) * ty * h(from[ix, iyp1, :]) +
    tx * ty * h(from[ixp1, iyp1, :])), β * to)

# Bilinear interpolation of `from` onto `to` with the precomputed `interp` indices and weights:
# `to = u(α * g(interpolate(h(from))), β * to)`, with `u = +` by default (`u = *` multiplies into `to`).
# `α`, `β` are scalars or arrays of the size of `to`; `h` is applied to the samples before
# interpolation, `g` after.
function bilinear_interpolate!(to::AbstractArray, from::AbstractArray, interp::BilinearInterpolator,
        α=true, β=false, g::G=identity, h::H=identity, u::U=+) where {G, H, U}
    if interp.can_copy
        _copy_kernel!(to, from, interp.ix, interp.iy, α, β, g, h, u)
    else
        _interp_kernel!(to, from, interp.ix, interp.iy, interp.ixp1, interp.iyp1,
            interp.tx, transpose(interp.ty), α, β, g, h, u)
    end
    return to
end

offsets_bbox(offsets) = (minimum(first, offsets), minimum(last, offsets)),
    (maximum(first, offsets), maximum(last, offsets))
function to_first_quadrant(offsets)
    lo, _ = offsets_bbox(offsets)
    return [offset .- lo for offset in offsets]
end
function padded_plate_size(sz::NTuple{2,Int}, offsets)
    lo, hi = offsets_bbox(offsets)
    return sz .+ ceil.(Int, hi) .- floor.(Int, lo)
end
function check_offsets(window_axes, plate_axes, offsets)
    isempty(offsets) && return
    lo, hi = offsets_bbox(offsets)
    required = map((ax, l, h) -> first(ax)+floor(Int, l):last(ax)+ceil(Int, h), window_axes, lo, hi)
    all(map(issubset, required, plate_axes)) || throw(ArgumentError(
        lazy"Offsets require plate indices $required, but the plate has axes $plate_axes"))
end

"""
    read_windows!(batch, plate, offsets[, α, β])

Read out `(nx, ny)` windows of a 2D `plate` at the given `offsets` and write them into the frames of
`batch`, bilinearly interpolating at non-integer offsets: `batch[x, y, k] = α * plate(x + dx, y + dy) +
β * batch[x, y, k]` with `(dx, dy) = offsets[k]`.

# Arguments
- `batch`: `(nx, ny, n)` output array, `n == length(offsets)`.
- `plate`: 2D array the windows are read from. It must contain every window.
- `offsets`: vector of `(dx, dy)` shifts in pixels; `(0, 0)` reads out `plate[1:nx, 1:ny]`. If offsets
  are non-integer, bilinear interpolation is used.
- `α` and `β`: optional scaling factors (default `true` and `false`, i. e. overwrite `batch`).
"""
function read_windows!(batch::AbstractArray, plate::AbstractArray, offsets::AbstractVector{<:NTuple{2}},
        α=true, β=false)
    ix, iy, ib = axes(batch)
    length(ib) == length(offsets) ||
        throw(DimensionMismatch(lazy"batch has $(length(ib)) frames, but $(length(offsets)) offsets were given"))
    check_offsets((ix, iy), axes(plate)[1:2], offsets)
    for j in ib
        interp = BilinearShift(batch, offsets[j])
        @views bilinear_interpolate!(batch[ix, iy, j], plate, interp, α, β)
    end
    return batch
end

"""
    read_windows(sz, plate, offsets)

Allocate a `(sz..., length(offsets))` array like `plate` and fill it with [`read_windows!`](@ref).
"""
read_windows(sz::NTuple{2,Int}, plate::AbstractArray, offsets::AbstractVector{<:NTuple{2}}) =
    read_windows!(similar(plate, sz..., length(offsets)), plate, offsets)
