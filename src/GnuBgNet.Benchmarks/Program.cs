// SPDX-License-Identifier: GPL-3.0-or-later

using BenchmarkDotNet.Configs;
using BenchmarkDotNet.Jobs;
using BenchmarkDotNet.Running;
using GnuBgNet;
using GnuBgNet.Benchmarks;
using GnuBgNet.Encoding;
using GnuBgNet.Evaluation;
using GnuBgNet.MatchEquity;
using GnuBgNet.MoveGeneration;
using GnuBgNet.Gpu;
using GnuBgNet.NeuralNet;
using GnuBgNet.Optimized;
using System.Diagnostics;

if (args.Length > 0 && args[0] == "--xg-bench")
{
    RunXgBench(args.Contains("--gammonbot"));
    return;
}
if (args.Length > 0 && args[0] == "--eval-compare")
{
    CompareEvals();
    return;
}
if (args.Length > 0 && args[0] == "--play-match")
{
    int games = args.Length > 1 && int.TryParse(args[1], out var n) ? n : 100;
    PlayMatch(games);
    return;
}

var config = DefaultConfig.Instance
    .WithOptions(ConfigOptions.DisableOptimizationsValidator)
    .AddJob(Job.ShortRun);

BenchmarkSwitcher.FromAssembly(typeof(Program).Assembly).Run(args, config);

static Board DecodeXgid(string xgid)
{
    // XGID board encoding (26 chars):
    //   char 0: Top player's bar
    //   chars 1-24: Points 1-24 (from Bottom's perspective)
    //   char 25: Bottom player's bar
    // Uppercase A-O = Bottom player (1-15 checkers)
    // Lowercase a-o = Top player (1-15 checkers)
    // Turn=1 in XGID means Bottom is on roll.
    // gnubg: Player = on-roll (Bottom), Opponent = off-roll (Top)
    // gnubg Player[0..23] = Bottom's points 1-24, Player[24] = Bottom's bar
    // gnubg Opponent[0..23] = Top's points from Top's perspective (mirrored), Opponent[24] = Top's bar

    var board = new Board();

    // Bottom (Player/on-roll) points 1-24
    for (int p = 1; p <= 24; p++)
    {
        char ch = xgid[p]; // chars 1-24 = points 1-24
        if (ch >= 'A' && ch <= 'O')
            board.Player[p - 1] = (uint)(ch - 'A' + 1);
    }
    // Bottom bar (char 25)
    if (xgid[25] >= 'A' && xgid[25] <= 'O')
        board.Player[24] = (uint)(xgid[25] - 'A' + 1);

    // Top (Opponent/off-roll) — gnubg mirrors opponent's perspective
    // Top's point j (1-indexed from Top's home) = Bottom's point (25-j)
    // So board index p in XGID (Bottom's perspective) maps to Opponent[24 - p]
    for (int p = 1; p <= 24; p++)
    {
        char ch = xgid[p];
        if (ch >= 'a' && ch <= 'o')
            board.Opponent[24 - p] = (uint)(ch - 'a' + 1);
    }
    // Top bar (char 0)
    if (xgid[0] >= 'a' && xgid[0] <= 'o')
        board.Opponent[24] = (uint)(xgid[0] - 'a' + 1);

    return board;
}

static void RunXgBench(bool useGammonBot)
{
    var dataDir = BenchmarkSetup.FindDataDir();
    var nets = NetworkSet.LoadBinary(Path.Combine(dataDir, "gnubg.wd"));
    var baseEvaluator = new Evaluator(nets);

    TurnSynchronousRolloutEngine turnSync;
    if (useGammonBot)
    {
        var modelPath = Path.Combine(dataDir, "..", "gnubgnet", "models", "sigmoid_aug_proper", "gammonbot.bin");
        if (!File.Exists(modelPath))
            modelPath = @"C:\git\github\customation\gnubgnet\models\sigmoid_aug_proper\gammonbot.bin";
        var gbNet = GammonBotNetwork.LoadBinary(modelPath);
        var gbBatch = new GammonBotBatchNetwork(gbNet);
        var gbEval = new GammonBotEvaluator(baseEvaluator, gbNet);
        turnSync = new TurnSynchronousRolloutEngine(
            gbEval, UndoStackMoveGenerator.Instance, GammonBotInputCalculator.Instance,
            gbBatch, gbBatch, gbBatch);
        Console.WriteLine("Using GammonBot distilled net (249→512→512→512→5)");
    }
    else
    {
        turnSync = new TurnSynchronousRolloutEngine(
            baseEvaluator, UndoStackMoveGenerator.Instance, SparseInputCalculator.Instance,
            new SimdBatchNeuralNetwork((NeuralNetwork)nets.Contact),
            new SimdBatchNeuralNetwork((NeuralNetwork)nets.Race),
            new SimdBatchNeuralNetwork((NeuralNetwork)nets.Crashed));
        Console.WriteLine("Using gnubg nets (0-ply)");
    }

    var board = DecodeXgid("---bB-DBB---bC---c-cabB-b-");
    var ml = MoveGenerator.GenerateMoves(board, 5, 4);

    // XG Roller++: 360 trials, 5-move truncation (10 half-moves)
    int trials = 1296, maxTurns = 10;
    var results = new List<(string Move, float[] Output)>();
    foreach (var move in ml.Moves)
    {
        var resultBoard = MoveGenerator.ApplyMoveAndSwap(board, move);
        var output = turnSync.RunRollout(resultBoard, trials, maxTurns: maxTurns, seed: 42, chequerPlies: 0);
        Evaluator.InvertEvaluation(output);
        results.Add((FormatMove(move.AnMove.AsSpan()), output));
    }

    results.Sort((a, b) => MatchEquityTable.MoneyEquity(b.Output)
        .CompareTo(MatchEquityTable.MoneyEquity(a.Output)));

    float bestEq = MatchEquityTable.MoneyEquity(results[0].Output);
    foreach (var (move, o) in results)
    {
        float eq = MatchEquityTable.MoneyEquity(o);
        float diff = eq - bestEq;
        Console.WriteLine($"  {move,-24} eq:{eq:+0.000;-0.000}{(diff == 0 ? "" : $" ({diff:+0.000;-0.000})")}");
        Console.WriteLine($"    Player:   {o[0]*100:F2}% (G:{o[1]*100:F2}% B:{o[2]*100:F2}%)");
        Console.WriteLine($"    Opponent: {(1-o[0])*100:F2}% (G:{o[3]*100:F2}% B:{o[4]*100:F2}%)");
    }
}

static void CompareEvals()
{
    var dataDir = BenchmarkSetup.FindDataDir();
    var nets = NetworkSet.LoadBinary(Path.Combine(dataDir, "gnubg.wd"));
    var gnubgEval = new Evaluator(nets);

    var modelPath = Path.Combine(dataDir, "..", "gnubgnet", "models", "sigmoid_aug_proper", "gammonbot.bin");
    if (!File.Exists(modelPath))
        modelPath = @"C:\git\github\customation\gnubgnet\models\sigmoid_aug_proper\gammonbot.bin";
    var gbNet = GammonBotNetwork.LoadBinary(modelPath);
    var gbEval = new GammonBotEvaluator(gnubgEval, gbNet);
    var gbInputCalc = GammonBotInputCalculator.Instance;

    var board = DecodeXgid("---bB-DBB---bC---c-cabB-b-");
    int die1 = 5, die2 = 4;
    var ml = MoveGenerator.GenerateMoves(board, die1, die2);

    Console.WriteLine($"Position: XGID=---bB-DBB---bC---c-cabB-b-  Dice: {die1}-{die2}  Moves: {ml.Moves.Count}\n");

    // gnubg 2-ply
    var gnubg2ply = new List<(string Move, float Equity, float[] Output)>();
    {
        var ec = EvalContext.WorldClass(); // 2-ply
        var evalMl = new MoveList();
        gnubgEval.FindnSaveBestMoves(evalMl, board, die1, die2, ec);
        foreach (var move in evalMl.Moves)
        {
            var output = move.EvalOutputs.AsSpan().Slice(0, 5).ToArray();
            float eq = move.Score;
            gnubg2ply.Add((FormatMove(move.AnMove.AsSpan()), eq, output));
        }
    }

    // gammonbot net with 2-ply search
    var gbSearchEval = gbEval.CreateSearchEvaluator();
    var gbResults = new List<(string Move, float Equity, float[] Output)>();
    {
        var ec = EvalContext.WorldClass(); // 2-ply
        var evalMl = new MoveList();
        gbSearchEval.FindnSaveBestMoves(evalMl, board, die1, die2, ec);
        // Moves are already sorted by 2-ply search score
        foreach (var move in evalMl.Moves)
        {
            var output = move.EvalOutputs.AsSpan().Slice(0, 5).ToArray();
            float eq = move.Score;
            gbResults.Add((FormatMove(move.AnMove.AsSpan()), eq, output));
        }
    }

    // Print side by side
    int maxRows = Math.Max(gnubg2ply.Count, gbResults.Count);
    Console.WriteLine($"{"gnubg 2-ply",-42}  {"GammonBot net + 2-ply search",-42}");
    Console.WriteLine(new string('-', 86));
    for (int i = 0; i < maxRows; i++)
    {
        string left = i < gnubg2ply.Count
            ? $"{i+1}. {gnubg2ply[i].Move,-20} eq:{gnubg2ply[i].Equity:+0.000;-0.000}"
            : "";
        string right = i < gbResults.Count
            ? $"{i+1}. {gbResults[i].Move,-20} eq:{gbResults[i].Equity:+0.000;-0.000}"
            : "";
        Console.WriteLine($"{left,-42}  {right,-42}");

        // Print probabilities
        if (i < gnubg2ply.Count || i < gbResults.Count)
        {
            var lo = i < gnubg2ply.Count ? gnubg2ply[i].Output : null;
            var ro = i < gbResults.Count ? gbResults[i].Output : null;
            string lp = lo != null
                ? $"   W:{lo[0]*100:F1}% G:{lo[1]*100:F1}% L:{(1-lo[0])*100:F1}% LG:{lo[3]*100:F1}%"
                : "";
            string rp = ro != null
                ? $"   W:{ro[0]*100:F1}% G:{ro[1]*100:F1}% L:{(1-ro[0])*100:F1}% LG:{ro[3]*100:F1}%"
                : "";
            Console.WriteLine($"{lp,-42}  {rp,-42}");
        }
    }
}

static void PlayMatch(int numGames)
{
    var dataDir = BenchmarkSetup.FindDataDir();
    var nets = NetworkSet.LoadBinary(Path.Combine(dataDir, "gnubg.wd"));
    var gnubgEval = new Evaluator(nets);

    var modelPath = Path.Combine(dataDir, "..", "gnubgnet", "models", "sigmoid_aug_proper", "gammonbot.bin");
    if (!File.Exists(modelPath))
        modelPath = @"C:\git\github\customation\gnubgnet\models\sigmoid_aug_proper\gammonbot.bin";
    var gbNet = GammonBotNetwork.LoadBinary(modelPath);
    var gbEval = new GammonBotEvaluator(gnubgEval, gbNet);

    var ec2ply = EvalContext.WorldClass(); // 2-ply for gnubg
    var ec0ply = new EvalContext { Plies = 0 }; // 0-ply for gammonbot (already ~2-ply quality)
    var rng = new System.Random(42);

    int gnubgWins = 0, gbWins = 0, gnubgGammons = 0, gbGammons = 0;
    int gnubgPoints = 0, gbPoints = 0;
    var sw = Stopwatch.StartNew();

    Console.WriteLine($"Playing {numGames} money games: gnubg 2-ply vs GammonBot 0-ply (distilled ~2-ply)");
    Console.WriteLine("gnubg = Player, GammonBot = Opponent");
    Console.WriteLine();

    for (int game = 0; game < numGames; game++)
    {
        var board = Board.Opening();
        // Alternate who goes first
        bool gnubgOnRoll = game % 2 == 0;
        int turnCount = 0;

        while (turnCount < 400)
        {
            // Check game over
            int playerOff = 0, oppOff = 0;
            for (int i = 0; i < 25; i++) { playerOff += (int)board.Player[i]; oppOff += (int)board.Opponent[i]; }
            playerOff = 15 - playerOff;
            oppOff = 15 - oppOff;

            if (playerOff >= 15 || oppOff >= 15)
            {
                // Someone won. Player array = side on roll.
                // If playerOff >= 15, the side on roll has borne off all.
                bool onRollWon = playerOff >= 15;
                bool gnubgWon = onRollWon == gnubgOnRoll;
                int loserOff = gnubgWon ? oppOff : playerOff;
                bool isGammon = loserOff == 0;
                int points = isGammon ? 2 : 1;

                if (gnubgWon) { gnubgWins++; gnubgPoints += points; if (isGammon) gnubgGammons++; }
                else { gbWins++; gbPoints += points; if (isGammon) gbGammons++; }
                break;
            }

            // Roll dice
            int d0 = rng.Next(1, 7), d1 = rng.Next(1, 7);

            // Find best move with the appropriate evaluator
            var ml = new MoveList();
            if (gnubgOnRoll)
            {
                gnubgEval.FindnSaveBestMoves(ml, board, d0, d1, ec2ply);
            }
            else
            {
                // GammonBot 0-ply: generate moves, score each with the net, pick best
                var rawMl = MoveGenerator.GenerateMoves(board, d0, d1);
                if (rawMl.Moves.Count > 0)
                {
                    float bestScore = float.MinValue;
                    int bestIdx = 0;
                    for (int m = 0; m < rawMl.Moves.Count; m++)
                    {
                        var resultBoard = MoveGenerator.ApplyMoveAndSwap(board, rawMl.Moves[m]);
                        Span<float> output = stackalloc float[5];
                        gbEval.EvaluatePosition(resultBoard, output);
                        Evaluator.InvertEvaluation(output);
                        float eq = MatchEquityTable.MoneyEquity(output);
                        rawMl.Moves[m].Score = eq;
                        if (eq > bestScore) { bestScore = eq; bestIdx = m; }
                    }
                    ml.Moves = rawMl.Moves;
                    ml.BestIndex = bestIdx;
                    ml.BestScore = bestScore;
                }
            }

            if (ml.Moves.Count > 0 && ml.BestIndex >= 0)
            {
                var bestMove = ml.Moves[ml.BestIndex];
                var newBoard = PositionId.FromKey(bestMove.Key);
                newBoard.SwapSides();
                board = newBoard;
            }
            else
            {
                // No legal moves, swap sides
                board.SwapSides();
            }

            gnubgOnRoll = !gnubgOnRoll;
            turnCount++;
        }

        if ((game + 1) % 10 == 0 || game == numGames - 1)
        {
            double elapsed = sw.Elapsed.TotalSeconds;
            double rate = (game + 1) / elapsed;
            Console.Write($"\r  Game {game + 1}/{numGames}  gnubg:{gnubgWins}({gnubgGammons}g) gb:{gbWins}({gbGammons}g)  " +
                $"pts:{gnubgPoints}-{gbPoints}  {rate:F1} games/s    ");
        }
    }

    sw.Stop();
    Console.WriteLine();
    Console.WriteLine();
    Console.WriteLine($"=== Results: {numGames} money games ===");
    Console.WriteLine($"  gnubg 2-ply:      {gnubgWins} wins ({gnubgGammons} gammons) = {gnubgPoints} points");
    Console.WriteLine($"  GammonBot 0-ply:  {gbWins} wins ({gbGammons} gammons) = {gbPoints} points");
    Console.WriteLine($"  Win rate: gnubg {100.0*gnubgWins/numGames:F1}% vs gb {100.0*gbWins/numGames:F1}%");
    Console.WriteLine($"  Time: {sw.Elapsed.TotalSeconds:F1}s ({numGames/sw.Elapsed.TotalSeconds:F1} games/s)");
}

static string FormatMove(ReadOnlySpan<int> anMove)
{
    var parts = new List<string>();
    for (int i = 0; i < anMove.Length; i += 2)
    {
        if (anMove[i] < 0) break;
        string src = anMove[i] == 24 ? "bar" : (anMove[i] + 1).ToString();
        string dst = anMove[i + 1] < 0 ? "off" : (anMove[i + 1] + 1).ToString();
        parts.Add($"{src}/{dst}");
    }
    return string.Join(" ", parts);
}
