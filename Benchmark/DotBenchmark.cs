using System;
using System.Linq;
using BenchmarkDotNet.Attributes;
using BenchmarkDotNet.Configs;
using BenchmarkDotNet.Jobs;
using BenchmarkDotNet.Running;
using BlasSharp;
using ILNumerics;
using NoMoreSlow.Math.LinearAlgebra.Algorithm;
using NoMoreSlow.Math.LinearAlgebra.Data;

namespace MatrixBenchmarks
{

    [MemoryDiagnoser]
    public class MatrixMultiplyBenchmarks
    {
        [Params(4, 16, 64, 258)] // 多个不同的维度
        public int N;

        private double[] A, B, C;
        private Array<double> iA, iB, iC;
        private Matrix<double> nA, nB, nC;

        [GlobalSetup]
        public void Setup()
        {
            var rnd = new Random(42);
            A = Enumerable.Range(0, N * N).Select(_ => rnd.NextDouble()).ToArray();
            B = Enumerable.Range(0, N * N).Select(_ => rnd.NextDouble()).ToArray();
            C = new double[N * N];

            iA = ILMath.vector(A).Reshape(N, N);
            iB = ILMath.vector(B).Reshape(N, N);
            iC = ILMath.zeros<double>(N, N);

            nA = new(N, N);
            nB = new(N, N);
            nC = new(N, N);
        }

        [Benchmark(Baseline = true)]
        public unsafe void OpenBlas_Dgemm()
        {
            fixed (double* pA = A)
            fixed (double* pB = B)
            fixed (double* pC = C)
            {
                // RowMajor 布局，C = A * B
                BlasSharp.OpenBlas.NativeMethods.cblas_dgemm(
                     CBLAS_ORDER.CblasRowMajor,
                     CBLAS_TRANSPOSE.CblasNoTrans,
                     CBLAS_TRANSPOSE.CblasNoTrans,
                     N, N, N,
                    1.0, pA, N,
                pB, N,
                0.0, pC, N);
            }
        }


        [Benchmark]
        public Array<double> ILNumerics_Multiply_RetArray()
        {
            return ILMath.multiply(iA, iB);
        }

        [Benchmark]
        public void ILNumerics_Multiply_OutArray()
        {
            ILMath.multiply(iA, iB, iC);
        }
        [Benchmark]
        public void NoMoreSlow_Multiply_OutArray()
        {
            nA.Mul(nB, nC);
        }
    }
}
