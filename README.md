# segreg

[![CI](https://github.com/cmcnulty/segreg/actions/workflows/ci.yml/badge.svg)](https://github.com/cmcnulty/segreg/actions/workflows/ci.yml)
[![Coverage](https://cmcnulty.github.io/segreg/coverage/badges/lines.svg)](https://cmcnulty.github.io/segreg/coverage/)
[![npm](https://img.shields.io/npm/v/segreg)](https://www.npmjs.com/package/segreg)
[![License](https://img.shields.io/npm/l/segreg)](https://www.npmjs.com/package/segreg)

Piecewise linear regression for JavaScript and TypeScript. When one straight line can't describe your data, segreg
finds where the trend changes, and fits a line to each part. It works out how many parts there are by itself.

**[Try the demo](https://cmcnulty.github.io/segreg/)**

This repo accompanies [Piecewise regression: when one line simply isn't enough](https://www.datadoghq.com/blog/engineering/piecewise-regression/), a blog post about Datadog's approach to piecewise regression. The code included here is intended to be minimal and readable; this is not a Swiss Army knife to solve all variations of piecewise regression problems.

This is a TypeScript port of that algorithm, with types included.

## Installation & dependencies

```bash
npm install segreg
```

Or clone this repo and build from source:

```bash
git clone https://github.com/cmcnulty/segreg.git
cd segreg
npm install
npm run build
```

The package has no runtime dependencies.

## Usage

Start by preparing your data as arrays of timestamps (independent variables) and values (dependent variables).

```typescript
import { piecewise } from 'segreg';

// Generate sample data
const t = Array.from({ length: 10 }, (_, i) => i);
const v = [...Array.from({ length: 5 }, (_, i) => 2 * i), ...Array.from({ length: 5 }, (_, i) => 10 - i)].map(
    (val) => val + (Math.random() - 0.5) * 2,
); // Add some noise
```

Now, you're ready to fit a piecewise linear regression.

```typescript
const model = piecewise(t, v);
```

`model` is a `FittedModel` object. You can inspect the fitted segments to see their domains and regression coefficients.

```typescript
console.log(model.segments.length); // Number of segments
console.log(model.segments);
// [
//   FittedSegment { start_t: 0, end_t: 4, coeffs: { intercept: ≈0, slope: ≈2 } },
//   FittedSegment { start_t: 5, end_t: 9, coeffs: { intercept: ≈15, slope: ≈-1 } }
// ]
```

The coefficients vary with the random noise. Without it, they're exactly 0 and 2, then 15 and -1.

You can access the coefficients and domain information from each segment:

```typescript
const segment = model.segments[0];
console.log(segment.start_t); // First t value in the segment
console.log(segment.end_t); // Last t value in the segment
console.log(segment.coeffs.intercept); // y-intercept
console.log(segment.coeffs.slope); // Slope
```

### Segment domains

`start_t` and `end_t` are the first and last `t` values of the data points a segment was fitted to. Both are included.
Each data point belongs to exactly one segment, and points with the same `t` always share a segment.

So consecutive segments don't touch. Between one segment's `end_t` and the next one's `start_t` (4 and 5 above) there
is a gap that no segment covers. Every data point falls in some segment, but a new `t` in a gap doesn't, so to
predict there, choose a rule, such as the nearer segment, or snap the segments together first (see
[Intersection detection](#intersection-detection)). Snapping sets `end_t` and the next `start_t` to the point where
the two lines cross. Where the lines don't cross near the boundary, the gap stays.

This differs from Datadog's Python original. There, `end_t` is the first `t` the segment no longer applies to,
which is the next segment's `start_t`, except for the last segment, where it's the last `t`. For the data above,
Python gives the first segment `end_t: 5`, and segreg gives 4.

## Advanced Features

### Intersection Detection

The library includes utilities for detecting and snapping segment intersections:

```typescript
import { findIntersection, adjustSegmentsToSnapIntersections } from 'segreg';

const model = piecewise(t, v);

// Find intersection between consecutive segments
if (model.segments.length >= 2) {
    const intersection = findIntersection(
        model.segments[0],
        model.segments[1],
        0.05, // snap radius ratio (5% of bounding box diagonal)
    );

    if (intersection.intersects) {
        console.log(`Intersection at t=${intersection.point.t}, y=${intersection.point.y}`);
    }
}

// Adjust all segments to snap to their intersections
const adjustedSegments = adjustSegmentsToSnapIntersections(model.segments, 0.05);
```

### A chosen number of lines

To approximate a curve with a set number of straight lines, pass `segments`. segreg keeps merging until that many
are left, so a smooth curve gets as close a fit as you ask for:

```typescript
const x = Array.from({ length: 40 }, (_, i) => i);
const y = x.map((i) => 1000 * 1.07 ** i); // exponential growth

piecewise(x, y).segments.length; // 3: the stopping rule finds where it bends most
piecewise(x, y, { segments: 8 }).segments.length; // 8
```

Each segment needs at least two points, so you can get fewer segments than you asked for when there aren't enough
points (10 segments from 6 points gives 3). `segments` must be a whole number of at least 1. With `segments`, the
stopping rule and its options are ignored.

### Tuning the stopping rule

Without `segments`, segreg places the breaks itself (see [How many segments to expect](#how-many-segments-to-expect)).
Two options adjust that. The defaults suit most data, and to get more or fewer segments you pass `segments` instead.

`min_stop_frac` (default 0.03, as in Datadog's original) is how much error, as a fraction of the error of one
straight line, a break must account for. It decides whether the data is split at all: if the biggest jump in error
while merging is less than that, the jump is treated as noise and you get one line. And segreg only stops before a
merge that adds at least that much error, so raising it usually gives fewer segments, and lowering it more. Lower it
with care: on a noisy straight line of 400 points, 0.01 gives 15 segments and 0.001 gives 87.

```typescript
// Only strong breaks
const model1 = piecewise(t, v, { min_stop_frac: 0.1 });

// Weaker breaks too, at the risk of splitting noise
const model2 = piecewise(t, v, { min_stop_frac: 0.01 });
```

`min_cost_frac` (default 1e-6) is a noise floor for exactly straight data. There every merge costs almost nothing, so
rounding (to cents, say) or floating-point error can look like a big jump and split the line. Merge costs below that
fraction of the data's total variation (sum of squared deviations from the mean) count as zero. At the default, a
break smaller than roughly 0.1% of the data's range is treated as noise.

```typescript
// Treat larger breaks as noise
const model3 = piecewise(t, v, { min_cost_frac: 1e-3 });

// No noise floor (behavior before 0.5.8)
const model4 = piecewise(t, v, { min_cost_frac: 0 });
```

Both can also be passed as the third and fourth arguments, as in earlier versions: `piecewise(t, v, 0.03, 1e-6)`.

## How many segments to expect

segreg merges neighboring segments, cheapest first, all the way to one line. Each merge adds error, and merges
cost more as the segments get longer. segreg keeps the result from just before the merge whose cost jumps the most
compared with the merge before it, as long as no segment there is very short. So it finds the places where the trend
changes most:

- Data with distinct phases splits cleanly: an S-curve into three lines (flat, rising, flat), a rise that levels
  off into two
- A wave gets one line for each rise and fall
- A smooth curve with no sharp bend, such as exponential growth, gets its strongest bends (three for the demo's
  exponential), not a close approximation with many lines. Pass `segments` for a closer approximation
- Noisy data needs enough points: with only a few dozen, noise can look like a bend. A noisy straight line of a few
  hundred points stays one segment
- An outlier, or a few points straddling a jump, isn't a segment of its own: segreg doesn't stop where a segment
  would have fewer than 5 points, or a tenth of the points in short data (at least 2). An outlier can still split an
  otherwise straight line in two

Datadog's original instead stops before the last merge whose cost jumps by more than any earlier jump, measured in
absolute terms. As later merges join longer segments and cost more, that comes late, so it rarely gives more than
two or three segments: three for the demo's wave, which has five rises and falls. segreg used it before 0.8.0.

## Development

```bash
npm test               # run the tests
npm run test:coverage  # with coverage
npm run lint           # ESLint and Prettier
npm run typecheck      # type-check the library, tests and demo
npm run demo:dev       # run the demo locally
```

### Releasing

```bash
npm run release:patch  # or release:minor, release:major
```

Run it on an up-to-date `main`. It checks lint, types and tests, bumps the version, and pushes the commit and tag.
The tag starts the [publish workflow](.github/workflows/publish.yml), which stages the release on npm with
provenance and creates the GitHub Release. To put it live, approve it with 2FA in the package's Staged Packages tab
on npmjs.com (or `npm stage approve <id>`). Don't run `npm publish` yourself.
