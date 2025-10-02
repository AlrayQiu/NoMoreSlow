using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace NoMoreSlow.Math.LinearAlgebra.Data;

unsafe public readonly struct Matrix<T> : IDisposable where T : unmanaged, INumber<T>
{
    public Matrix(int row, int col)
    {

        data = (T*)Marshal.AllocHGlobal(row * col * sizeof(T));

        stride = col;
        rowCount = row;
        colCount = col;
        init = 0;
        parentCol = 0;
        isSubMat = false;
    }
    private Matrix(int row, int col, int init, int parentCol, T* data)
    {
        this.data = data;

        stride = parentCol;
        rowCount = row;
        colCount = col;
        this.init = init;
        this.parentCol = parentCol;
        isSubMat = init is not 0;
    }

    readonly internal T* data;

    readonly internal int stride;
    readonly public int rowCount;
    readonly public int colCount;
    readonly internal int init;
    readonly internal int parentCol;
    readonly internal bool isSubMat;

    public Matrix<T> this[Range rows, Range cols]
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => new(
            rowCount, colCount,
            (rows.Start.IsFromEnd ? rowCount - rows.Start.Value : rows.Start.Value) * stride
            + (cols.Start.IsFromEnd ? colCount - cols.Start.Value : cols.Start.Value),
            isSubMat ? parentCol : colCount,
            data
        );
    }

    public ref T this[int x, int y]
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => ref data[x * stride + y];
    }
    public void Dispose()
    {
        Marshal.FreeHGlobal((nint)data);
    }
}