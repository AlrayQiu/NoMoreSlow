using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NoMoreSlow.Math.LinearAlgebra.Algorithm.Interop;

using System;
using System.Numerics;
using System.Runtime.CompilerServices;

public static unsafe class Gemm
{
    // C = A(MxK) * B(KxN) + C(MxN), 行主序，stride==列数: A行宽=K, B行宽=N, C行宽=N
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MultiplyAdd<T>(T* A, int M, int K, T* B, int N, T* C)
        where T : unmanaged, INumber<T>
    {
        GemmAvx2FmaDouble.MultiplyAdd((double*)A, M, K, (double*)B, N, (double*)C);
        // if (typeof(T) == typeof(float)) GemmAvx2FmaFloat.MultiplyAdd((float*)A, M, K, (float*)B, N, (float*)C);
        // else if (typeof(T) == typeof(double)) GemmAvx2FmaDouble.MultiplyAdd((double*)A, M, K, (double*)B, N, (double*)C);
        // else throw new Exception();
        // MultiplyAddScalar(A, M, K, B, N, C);
    }


    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void MultiplyAddScalar<T>(T* A, int M, int K, T* B, int N, T* C)
        where T : unmanaged, INumber<T>
    {
        for (int i = 0; i < M; i++)
        {
            T* aRow = A + i * K;
            T* cRow = C + i * N;

            for (int j = 0; j < N; j++)
            {
                T acc = cRow[j];
                for (int k = 0; k < K; k++)
                    acc += aRow[k] * B[k * N + j];
                cRow[j] = acc;
            }
        }
    }
}


public static unsafe class GemmAvx2FmaFloat
{
    // C = A(MxK) * B(KxN) + C(MxN)
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MultiplyAdd(float* A, int M, int K, float* B, int N, float* C)
    {
        if (!Avx.IsSupported || !Avx2.IsSupported)
            throw new PlatformNotSupportedException("AVX2 required.");

        int V = 8; // 256-bit 寄存器能装 8 个 float

        for (int i = 0; i < M; i++)
        {
            float* aRow = A + i * K;
            float* cRow = C + i * N;

            int j = 0;
            for (; j <= N - V; j += V)
            {
                // 加载 C[i, j..j+7]
                Vector256<float> acc = Avx.LoadVector256(cRow + j);

                for (int k = 0; k < K; k++)
                {
                    // 广播 A[i,k]
                    Vector256<float> aVec = Vector256.Create(aRow[k]);
                    // 加载 B[k, j..j+7]
                    Vector256<float> bVec = Avx.LoadVector256(B + k * N + j);

                    // FMA: acc = aVec * bVec + acc
                    acc = Fma.IsSupported
                        ? Fma.MultiplyAdd(aVec, bVec, acc)
                        : Avx.Add(acc, Avx.Multiply(aVec, bVec));
                }

                // 写回 C
                Avx.Store(cRow + j, acc);
            }

            // 尾部标量处理
            for (; j < N; j++)
            {
                float acc = cRow[j];
                for (int k = 0; k < K; k++)
                    acc += aRow[k] * B[k * N + j];
                cRow[j] = acc;
            }
        }
    }
}
public static unsafe class GemmAvx2FmaDouble
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MultiplyAdd(double* A, int M, int K, double* B, int N, double* C)
    {
        if (!Avx.IsSupported)
            throw new PlatformNotSupportedException("AVX required.");

        int V = 4; // 256-bit 寄存器能装 4 个 double

        for (int i = 0; i < M; i++)
        {
            double* aRow = A + i * K;
            double* cRow = C + i * N;

            int j = 0;
            for (; j <= N - V; j += V)
            {
                Vector256<double> acc = Avx.LoadVector256(cRow + j);

                for (int k = 0; k < K; k++)
                {
                    Vector256<double> aVec = Vector256.Create(aRow[k]);
                    Vector256<double> bVec = Avx.LoadVector256(B + k * N + j);

                    acc = Fma.IsSupported
                        ? Fma.MultiplyAdd(aVec, bVec, acc)
                        : Avx.Add(acc, Avx.Multiply(aVec, bVec));
                }

                Avx.Store(cRow + j, acc);
            }

            for (; j < N; j++)
            {
                double acc = cRow[j];
                for (int k = 0; k < K; k++)
                    acc += aRow[k] * B[k * N + j];
                cRow[j] = acc;
            }
        }
    }
}
