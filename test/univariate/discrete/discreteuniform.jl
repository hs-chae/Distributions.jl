using Distributions
using OffsetArrays

using Random
using Test

# #1474
@testset "median and quantile" begin
    for (a, b) in ((-8, -6), (-8, -5), (-5, 1), (-5, 2), (-2, 3), (-2, 4), (2, 4), (2, 5))
        d = DiscreteUniform(a, b)

        for x in a:b
            @test @inferred(quantile(d, cdf(d, x))) === x
        end

        @test @inferred(median(d)) === quantile(d, 1//2)
    end
end

@testset "type stability regression tests" begin
    @test @inferred(mgf(DiscreteUniform(2, 5), 0//1)) === 1.0
    @test @inferred(cf(DiscreteUniform(1, 3), 0//1)) === 1.0 + 0.0im
end

@testset "fit: array indexing (#1253)" begin
    x = shuffle(10:20)
    for data in (x, OffsetArray(x, -5:5))
        @test fit(DiscreteUniform, data) == DiscreteUniform(10, 20)
    end
end

@testset "characteristic function equals the probability mass sum" begin
    for (a, b) in ((0, 0), (-3, -3), (-4, 2), (1, 5), (0, 7)),
        t in (0.0, -1.0, 1.0, -2pi, 2pi, 2pi - 1e-12, 2pi + 1e-12)
        reference = setprecision(256) do
            sum(cis(BigFloat(k) * BigFloat(t)) for k in a:b) / (b - a + 1)
        end
        got = cf(DiscreteUniform(a, b), t)
        @test isapprox(got, reference; atol=2e-13, rtol=2e-13)
        @test isapprox(cf(DiscreteUniform(a, b), -t), conj(got); atol=2e-13)
        @test abs(got) <= 1 + 2e-13
    end
end

@testset "characteristic function working precision" begin
    d = DiscreteUniform(-2, 4)
    @test cf(d, Float32(0.3)) isa ComplexF32
    setprecision(256) do
        t = BigFloat(1) / 3
        reference = sum(cis(BigFloat(k) * t) for k in -2:4) / 7
        @test isapprox(cf(d, t), reference; atol=big"1e-70", rtol=big"1e-70")
    end
end


@testset "large integer characteristic phase" begin
    for T in (Float32, Float64), a in (2^53+1, -(2^53+1), typemax(Int)-8, typemin(Int)+8), width in (0,1,3), t in T.((0, 1, -1, 4, 2pi, prevfloat(2pi), nextfloat(2pi)))
        d = DiscreteUniform(a,a+width)
        expected = setprecision(BigFloat,256) do
            Complex{T}(sum(cis(BigFloat(k)*BigFloat(t)) for k in a:(a+width))/(width+1))
        end
        @test cf(d,t) isa Complex{T}
        @test cf(d,t) ≈ expected atol=4eps(T) rtol=4eps(T)
    end
end
