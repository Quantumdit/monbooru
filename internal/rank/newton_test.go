package rank

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"testing"
)

// solveTo builds the problem and solves it to tolerance.
func solveTo(t *testing.T, votes []Vote, tagsOf map[int64][]int64, adjustmentPrecision, tagPrecision, tolerance float64) (*problem, []float64, solveStats) {
	t.Helper()
	p, err := newProblem(votes, tagsOf, adjustmentPrecision, tagPrecision)
	if err != nil {
		t.Fatal(err)
	}
	x, stats, err := solve(context.Background(), p, nil, tolerance, fitMaxIterations)
	if err != nil {
		t.Fatal(err)
	}
	return p, x, stats
}

func gradientAt(p *problem, x []float64) []float64 {
	gap, curvature, g := make([]float64, len(p.left)), make([]float64, len(p.left)), make([]float64, p.unknowns())
	p.gaps(x, gap)
	p.gradient(x, gap, g, curvature)
	return g
}

// Until it replaces the coordinate fit, the solver must find the same answer
// and the same uncertainties as fitVotes, run to its tightest tolerance.
func TestSolveMatchesCoordinateFit(t *testing.T) {
	lib := newTaggedLibrary(rand.New(rand.NewPCG(502, 754)), 300, 30, 3, 8, tagSimModel)
	simulated := simulateVotes(rand.New(rand.NewPCG(754, 502)), lib.truth, 600, tiesAndSkips)
	problemV, problemTags := problemVotes()
	taggedV, taggedTags := taggedVotes()
	cases := []struct {
		name                              string
		votes                             []Vote
		tagsOf                            map[int64][]int64
		adjustmentPrecision, tagPrecision float64
	}{
		{"untagged", metricGateVotes(), nil, 0.25, 1},
		{"tagged", taggedV, taggedTags, 1, 4},
		{"repeated and missing tags", problemV, problemTags, 0.5, 4},
		{"simulated library", simulated, lib.tagsOfVoted(simulated), 1, 16},
	}
	for _, c := range cases {
		want, err := fitVotes(context.Background(), c.votes, c.tagsOf, c.adjustmentPrecision, c.tagPrecision, exactTolerance)
		if err != nil {
			t.Fatal(err)
		}
		p, x, _ := solveTo(t, c.votes, c.tagsOf, c.adjustmentPrecision, c.tagPrecision, 1e-10)
		got, err := p.fitted(x)
		if err != nil {
			t.Fatal(err)
		}
		sameFit(t, c.name+": own adjustments", got.Adjustments, want.Adjustments, 1e-7)
		sameFit(t, c.name+": tag weights", got.Tags, want.Tags, 1e-7)
	}
}

func TestSolveReachesTolerance(t *testing.T) {
	votes, tagsOf := problemVotes()
	for _, tolerance := range []float64{1e-2, 1e-4, 1e-8} {
		p, x, stats := solveTo(t, votes, tagsOf, 0.5, 4, tolerance)
		if g := norm(gradientAt(p, x)); g > tolerance {
			t.Errorf("tolerance %v: gradient length %v after %d iterations", tolerance, g, stats.iterations)
		}
	}
}

// Ten groups of 300 images, each group with its own tag, about 40 votes per
// image and a single vote between neighbouring groups: groups that barely
// meet are where a stopping rule on step size can stop far from the answer.
// Stopping on the gradient comes with a bound: every unknown is within the
// gradient's length ÷ the smallest prior precision of the answer.
func TestSolveStopsCloseOnGroupsThatBarelyMeet(t *testing.T) {
	const groups, size = 10, 300
	rng := rand.New(rand.NewPCG(502, 754))
	truth := make([]float64, groups*size)
	for i := range truth {
		truth[i] = rng.NormFloat64()
	}
	var votes []Vote
	tagsOf := map[int64][]int64{}
	for g := range groups {
		offset := int64(g * size)
		for _, v := range simulateVotes(rng, truth[g*size:(g+1)*size], 20*size, sidesOnly) {
			votes = append(votes, vote(v.Left+offset, v.Right+offset, v.Outcome))
		}
		for i := range int64(size) {
			tagsOf[offset+i+1] = []int64{int64(1000 + g)}
		}
		if g > 0 {
			votes = append(votes, vote(offset, offset+1, LeftWins))
		}
	}
	const adjustmentPrecision, tagPrecision = 0.5, 4.0
	p, loose, _ := solveTo(t, votes, tagsOf, adjustmentPrecision, tagPrecision, fitTolerance)
	_, exact, _ := solveTo(t, votes, tagsOf, adjustmentPrecision, tagPrecision, 1e-10)

	strength, exactStrength := make([]float64, len(p.imageIDs)), make([]float64, len(p.imageIDs))
	p.sumPerImage(loose)
	copy(strength, p.imageSum)
	p.sumPerImage(exact)
	copy(exactStrength, p.imageSum)
	worst := 0.0
	for i := range strength {
		worst = math.Max(worst, math.Abs(strength[i]-exactStrength[i]))
	}
	if worst > 0.1*onePoint {
		t.Errorf("stopping at %v left an image %.3f points from the exact answer, want under 0.1", fitTolerance, worst/onePoint)
	}
	distance := 0.0
	for j := range loose {
		distance += (loose[j] - exact[j]) * (loose[j] - exact[j])
	}
	if bound := fitTolerance / min(adjustmentPrecision, tagPrecision); math.Sqrt(distance) > bound {
		t.Errorf("distance from the exact answer = %v, beyond the bound %v", math.Sqrt(distance), bound)
	}
}

func TestSolveStartingPoint(t *testing.T) {
	votes, tagsOf := problemVotes()
	p, answer, _ := solveTo(t, votes, tagsOf, 0.5, 4, 1e-10)

	x, stats, err := solve(context.Background(), p, answer, 1e-8, fitMaxIterations)
	if err != nil {
		t.Fatal(err)
	}
	if stats.iterations != 0 {
		t.Errorf("starting at the answer took %d iterations, want 0", stats.iterations)
	}
	for j := range x {
		if x[j] != answer[j] {
			t.Fatalf("starting at the answer moved unknown %d from %v to %v", j, answer[j], x[j])
		}
	}

	fromNil, _, err := solve(context.Background(), p, nil, 1e-8, fitMaxIterations)
	if err != nil {
		t.Fatal(err)
	}
	fromZeros, _, err := solve(context.Background(), p, make([]float64, p.unknowns()), 1e-8, fitMaxIterations)
	if err != nil {
		t.Fatal(err)
	}
	for j := range fromNil {
		if fromNil[j] != fromZeros[j] {
			t.Fatalf("starting from nil and from zeros differ at unknown %d: %v and %v", j, fromNil[j], fromZeros[j])
		}
	}

	if _, _, err := solve(context.Background(), p, make([]float64, 3), 1e-8, fitMaxIterations); err == nil {
		t.Errorf("a starting point of the wrong length was accepted")
	}
}

func TestSolveStopsAtMaxIterations(t *testing.T) {
	votes, tagsOf := problemVotes()
	p, err := newProblem(votes, tagsOf, 0.5, 4)
	if err != nil {
		t.Fatal(err)
	}
	x, stats, err := solve(context.Background(), p, nil, 1e-12, 1)
	if err != nil {
		t.Fatal(err)
	}
	if stats.iterations != 1 {
		t.Errorf("%d iterations, want 1", stats.iterations)
	}
	if norm(gradientAt(p, x)) <= 1e-12 {
		t.Errorf("one iteration already reached the tolerance; the cap wasn't tested")
	}
}

func TestSolveStopsWhenCancelled(t *testing.T) {
	votes, tagsOf := problemVotes()
	p, err := newProblem(votes, tagsOf, 0.5, 4)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, _, err := solve(ctx, p, nil, 1e-8, fitMaxIterations); !errors.Is(err, context.Canceled) {
		t.Errorf("solve with a cancelled context: %v, want context.Canceled", err)
	}
}

// Asking for a gradient of exactly 0 runs into floating-point limits; the
// solver must still return an answer. Here CG's guard against dividing by 0
// ends it, at a gradient around 10⁻⁸.
func TestSolveAtThePrecisionLimit(t *testing.T) {
	votes, tagsOf := problemVotes()
	p, x, stats := solveTo(t, votes, tagsOf, 0.5, 4, 0)
	g := norm(gradientAt(p, x))
	if g > 1e-7 || stats.iterations == fitMaxIterations {
		t.Errorf("gradient length %v after %d iterations (no decrease: %v), want under 1e-7 before the cap", g, stats.iterations, stats.noDecrease)
	}
	t.Logf("stopped at gradient length %v after %d iterations (no decrease: %v)", g, stats.iterations, stats.noDecrease)
}

func TestFittedLeavesOutTagsNoVoteInforms(t *testing.T) {
	votes := []Vote{vote(1, 2, LeftWins), vote(2, 3, Tie)}
	tagsOf := map[int64][]int64{1: {tagA, tagB}, 2: {tagA}, 3: {tagA}}
	p, x, _ := solveTo(t, votes, tagsOf, 1, 4, 1e-10)
	f, err := p.fitted(x)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := f.Tags[tagA]; ok {
		t.Errorf("tag A, on every image, was fitted: %+v", f.Tags[tagA])
	}
	if _, ok := f.Tags[tagB]; !ok {
		t.Errorf("tag B, on one side of a vote, wasn't fitted")
	}
	if len(f.Adjustments) != 3 {
		t.Errorf("%d own adjustments, want 3", len(f.Adjustments))
	}
}
