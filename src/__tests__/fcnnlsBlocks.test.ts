import { Matrix } from 'ml-matrix';
import { expect, test } from 'vitest';

import { activeSet } from '../activeSet.ts';
import { fcnnls } from '../fcnnls.ts';

import { assertResult } from './assertResult.ts';

// Columns 0 and 1 form one block, columns 3 and 4 another, and column 2 is
// zero.
const X = new Matrix([
  [1, 0, 0, 0, 0],
  [1, 1, 0, 0, 0],
  [0, 1, 0, 0, 0],
  [0, 0, 0, 1, 0],
  [0, 0, 0, 2, 1],
  [0, 0, 0, 0, 1],
]);

// The first column of Y is X·[2, 3, 0, 1, 4]. In the second one, the least
// squares solution of the first block is [4/3, -2/3], so the constraint holds
// its second value at 0.
const Y = new Matrix([
  [2, 1],
  [5, 1],
  [3, -1],
  [1, 0],
  [6, 0],
  [4, 0],
]);

const solution = new Matrix([
  [2, 1],
  [3, 0],
  [0, 0],
  [1, 0],
  [4, 0],
]);

test('independent blocks', () => {
  assertResult(fcnnls(X, Y), solution, 10);
});

test('independent blocks give the same K as the whole matrix', () => {
  const { K } = fcnnls(X, Y);
  const whole = activeSet(X.gram(), X.transposeMultiply(Y), {
    maxIterations: 15,
    gradientTolerance: 1e-5,
  });

  for (let i = 0; i < K.rows; i++) {
    for (let j = 0; j < K.columns; j++) {
      expect(K.get(i, j)).toBeCloseTo(whole.get(i, j), 12);
    }
  }
});

test('each block gets the full maxIterations', () => {
  // Two copies of one block. Each needs one iteration, for a different column
  // of Y, so the call throws if the blocks share a budget of 2.
  const twoBlocks = new Matrix([
    [1, 1, 0, 0, 0, 0],
    [0, 1, 1, 0, 0, 0],
    [0, 0, 1, 0, 0, 0],
    [0, 0, 0, 1, 1, 0],
    [0, 0, 0, 0, 1, 1],
    [0, 0, 0, 0, 0, 1],
  ]);
  const targets = new Matrix([
    [-2, 2],
    [2, 2],
    [0, 1],
    [2, -2],
    [2, 2],
    [1, 0],
  ]);
  const expected = new Matrix([
    [0, 1],
    [0, 1],
    [1, 1],
    [1, 0],
    [1, 0],
    [1, 1],
  ]);

  assertResult(fcnnls(twoBlocks, targets, { maxIterations: 2 }), expected, 10);
});

test('info follows the blocks step by step', () => {
  // Block A, columns 0 to 2, needs 4 steps. Block B, columns 3 and 4, needs 2,
  // so it stays at its last step from step 2 on.
  const uneven = new Matrix([
    [2, 2, 2, 0, 0],
    [0, 1, 1, 0, 0],
    [0, 2, 2, 0, 0],
    [1, 0, 1, 0, 0],
    [0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 1, 1],
  ]);
  const y = Matrix.columnVector([1, -1, -1, -3, -2, -3, 1]);
  const blockA = fcnnls(uneven.subMatrix(0, 3, 0, 2), y.subMatrix(0, 3, 0, 0), {
    info: true,
  }).info.rse;
  const blockB = fcnnls(uneven.subMatrix(4, 6, 3, 4), y.subMatrix(4, 6, 0, 0), {
    info: true,
  }).info.rse;
  const { K, info } = fcnnls(uneven, y, { info: true });

  expect(blockA).toHaveLength(4);
  expect(blockB).toHaveLength(2);
  expect(info.iterations).toBe(4);
  expect(info.rse).toHaveLength(4);

  for (let step = 0; step < 4; step++) {
    const errorA = blockA[step][0];
    const errorB = blockB[Math.min(step, 1)][0];

    expect(info.rse[step][0]).toBeCloseTo(Math.hypot(errorA, errorB), 12);
  }

  expect(K.to2DArray()).toStrictEqual(fcnnls(uneven, y).K.to2DArray());
});

test('a matrix of zeros gives zeros', () => {
  const { K } = fcnnls(Matrix.zeros(3, 2), [[1], [2], [3]]);

  expect(K.to2DArray()).toStrictEqual([[0], [0]]);
});

test('a matrix of zeros, with info, gives the error of K = 0', () => {
  const { K, info } = fcnnls(Matrix.zeros(3, 2), [[1], [2], [3]], {
    info: true,
  });

  expect(K.to2DArray()).toStrictEqual([[0], [0]]);
  expect(info).toStrictEqual({ iterations: 1, rse: [[Math.sqrt(14)]] });
});

test('Y must have as many rows as X', () => {
  expect(() => fcnnls(X, [[1], [2]])).toThrow(
    'ERROR: matrix size not compatible',
  );
});
