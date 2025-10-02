
using BenchmarkDotNet.Configs;
using BenchmarkDotNet.Jobs;
using BenchmarkDotNet.Running;
using MatrixBenchmarks;

var job = Job.Default
    .WithLaunchCount(1)
    .WithWarmupCount(5)
    .WithIterationCount(20); // 提高迭代次数，结果更稳定

var config = ManualConfig.Create(DefaultConfig.Instance)
    .AddJob(job);

BenchmarkRunner.Run<MatrixMultiplyBenchmarks>(config);

