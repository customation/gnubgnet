// SPDX-License-Identifier: GPL-3.0-or-later
// Adapter that makes the GammonBot net usable as a drop-in for gnubg's
// contact/race/crashed nets inside the Evaluator's n-ply search.

namespace GnuBgNet.NeuralNet;

/// <summary>
/// Wraps a <see cref="GammonBotNetwork"/> so it can slot into a <see cref="NetworkSet"/>
/// as a contact/race/crashed/prune net. The Evaluator passes gnubg-format inputs,
/// but this adapter ignores them and evaluates the board stored by
/// <see cref="BoardCapturingInputCalculator"/> during the preceding input calculation step.
/// </summary>
public sealed class GammonBotNetAdapter : INeuralNetwork
{
    private readonly GammonBotNetwork _net;
    private readonly GammonBotInputCalculator _inputCalc = GammonBotInputCalculator.Instance;

    public GammonBotNetAdapter(GammonBotNetwork net, int spoofInputCount)
    {
        _net = net;
        InputCount = spoofInputCount;
    }

    public int InputCount { get; }
    public int HiddenCount => _net.HiddenCount;
    public int OutputCount => _net.OutputCount;
    public float BetaHidden => _net.BetaHidden;
    public float BetaOutput => _net.BetaOutput;
    public bool Trained => true;

    public void Evaluate(ReadOnlySpan<float> input, Span<float> output, NNState? state = null)
    {
        var board = BoardCapturingInputCalculator.LastBoard
            ?? throw new InvalidOperationException("No board captured — use BoardCapturingInputCalculator");

        Span<float> gbInput = stackalloc float[249];
        _inputCalc.CalculateContactInputs(board, gbInput);
        _net.Evaluate(gbInput, output);
    }
}

/// <summary>
/// Input calculator that captures the board reference during input computation,
/// then delegates to the standard calculator. The captured board is used by
/// <see cref="GammonBotNetAdapter"/> which ignores the standard inputs.
/// </summary>
public sealed class BoardCapturingInputCalculator : IInputCalculator
{
    private readonly IInputCalculator _inner;

    [ThreadStatic] internal static Board? LastBoard;

    public BoardCapturingInputCalculator(IInputCalculator inner) => _inner = inner;

    public void BaseInputs(Board board, Span<float> arInput)
    {
        LastBoard = board;
        _inner.BaseInputs(board, arInput);
    }

    public void CalculateContactInputs(Board board, Span<float> arInput)
    {
        LastBoard = board;
        _inner.CalculateContactInputs(board, arInput);
    }

    public void CalculateRaceInputs(Board board, Span<float> arInput)
    {
        LastBoard = board;
        _inner.CalculateRaceInputs(board, arInput);
    }

    public void CalculateCrashedInputs(Board board, Span<float> arInput)
    {
        LastBoard = board;
        _inner.CalculateCrashedInputs(board, arInput);
    }
}
