
using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using NoMoreSlow.Math.LinearAlgebra.Algorithm.Interop;
using NoMoreSlow.Math.LinearAlgebra.Data;

namespace NoMoreSlow.Math.LinearAlgebra.Algorithm;

public static class Matrix
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe Matrix<T> Mul<T>(this Matrix<T> a, Matrix<T> b, Matrix<T> outMat) where T : unmanaged, INumber<T>
    {
        Debug.Assert(a.colCount == b.rowCount);
        Debug.Assert(outMat.rowCount == a.rowCount);
        Debug.Assert(outMat.colCount == a.colCount);


        Gemm.MultiplyAdd(a.data, a.rowCount, a.colCount, b.data, b.colCount, outMat.data);

        return outMat;
    }
}