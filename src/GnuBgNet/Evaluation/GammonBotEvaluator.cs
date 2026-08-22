// SPDX-License-Identifier: GPL-3.0-or-later
// Evaluator using the GammonBot distilled neural network.
// Delegates bearoff/game-over to the standard Evaluator,
// uses the gammonbot net for all NN-evaluated positions.

using GnuBgNet.NeuralNet;

namespace GnuBgNet.Evaluation;

/// <summary>
/// Position evaluator using the GammonBot distilled network.
/// The gammonbot net is a single unified network trained on gnubg 2-ply evaluations.
/// It handles all position types (contact, race, crashed) without classification routing.
/// Bearoff and game-over positions are delegated to the underlying gnubg evaluator.
/// </summary>
public sealed class GammonBotEvaluator : IPositionEvaluator
{
    private const int GammonBotInputSize = 249;

    private readonly Evaluator _baseEvaluator;
    private readonly INeuralNetwork _net;
    private readonly GammonBotInputCalculator _inputCalc = GammonBotInputCalculator.Instance;

    public GammonBotEvaluator(Evaluator baseEvaluator, INeuralNetwork gammonBotNet)
    {
        _baseEvaluator = baseEvaluator;
        _net = gammonBotNet;
    }

    public PositionClass ClassifyPosition(Board board)
        => _baseEvaluator.ClassifyPosition(board);

    public void EvaluatePosition(Board board, Span<float> output)
    {
        var pc = ClassifyPosition(board);
        EvaluatePositionByClass(board, output, pc);
    }

    public void EvaluatePositionByClass(Board board, Span<float> output, PositionClass pc)
    {
        switch (pc)
        {
            case PositionClass.Over:
            case PositionClass.Hypergammon1:
            case PositionClass.Hypergammon2:
            case PositionClass.Hypergammon3:
            case PositionClass.BearoffTwoSided:
            case PositionClass.Bearoff2:
            case PositionClass.BearoffOneSided:
                // Delegate exact evaluations to the standard evaluator
                _baseEvaluator.EvaluatePositionByClass(board, output, pc);
                break;

            default:
                // Use the gammonbot net for contact/race/crashed
                EvalWithGammonBotNet(board, output);
                break;
        }
    }

    /// <summary>
    /// Create an Evaluator backed by the gammonbot net for use in n-ply search.
    /// The gammonbot net is installed as contact/race/crashed net via adapters,
    /// so the Evaluator's built-in minimax search uses it for leaf evaluation.
    /// A <see cref="BoardCapturingInputCalculator"/> is used so the adapter can
    /// access the board even though the Evaluator only passes pre-computed inputs.
    /// </summary>
    public Evaluator CreateSearchEvaluator()
    {
        var gbNet = (GammonBotNetwork)_net;
        var nets = new NetworkSet
        {
            Contact = new GammonBotNetAdapter(gbNet, Constants.NumContactInputs),
            Race = new GammonBotNetAdapter(gbNet, Constants.NumRaceInputs),
            Crashed = new GammonBotNetAdapter(gbNet, Constants.NumCrashedInputs),
            PruneContact = new GammonBotNetAdapter(gbNet, Constants.NumPruningInputs),
            PruneCrashed = new GammonBotNetAdapter(gbNet, Constants.NumPruningInputs),
            PruneRace = new GammonBotNetAdapter(gbNet, Constants.NumPruningInputs),
        };

        var capturingCalc = new BoardCapturingInputCalculator(DefaultInputCalculator.Instance);
        return new Evaluator(nets,
            _baseEvaluator.OneSidedBearoff,
            _baseEvaluator.TwoSidedBearoff,
            inputCalculator: capturingCalc);
    }

    public void EvaluatePositionPlied(Board board, Span<float> output, int nPlies, bool usePrune = true)
        => _baseEvaluator.EvaluatePositionPlied(board, output, nPlies, usePrune);

    public void EvaluatePositionPlied(Board board, Span<float> output, int nPlies, bool usePrune,
        EvalContext? ec, CubeInfo? ci = null)
        => _baseEvaluator.EvaluatePositionPlied(board, output, nPlies, usePrune, ec, ci);

    public void FindnSaveBestMoves(MoveList ml, Board board, int nDice0, int nDice1,
        EvalContext ec, MoveFilter[,]? moveFilters = null)
        => _baseEvaluator.FindnSaveBestMoves(ml, board, nDice0, nDice1, ec, moveFilters);

    public void GeneralEvaluationEPlied(Board board, Span<float> arOutput,
        CubeInfo ci, EvalContext ec, int nPlies)
        => _baseEvaluator.GeneralEvaluationEPlied(board, arOutput, ci, ec, nPlies);

    public bool EvaluatePerfectCubeful(Board board, Span<float> arEquity)
        => _baseEvaluator.EvaluatePerfectCubeful(board, arEquity);

    public int GameStatus(Board board)
        => _baseEvaluator.GameStatus(board);

    public void FlushCaches()
        => _baseEvaluator.FlushCaches();

    private void EvalWithGammonBotNet(Board board, Span<float> output)
    {
        Span<float> inputs = stackalloc float[GammonBotInputSize];
        _inputCalc.CalculateContactInputs(board, inputs);
        _net.Evaluate(inputs, output);
    }
}
