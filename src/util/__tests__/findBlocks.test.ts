import { Matrix } from 'ml-matrix';
import { expect, test } from 'vitest';

import { findBlocks } from '../findBlocks.ts';

test('columns linked through a shared row, and a column of zeros', () => {
  const X = new Matrix([
    [1, 0, 0, 0, 0, 0],
    [0, 0, 2, 0, 0, 3],
    [0, 0, 0, 0, 0, 0],
    [0, 4, 0, 0, 5, 0],
    [6, 0, 0, 0, 0, 7],
  ]);

  expect(findBlocks(X.gram())).toStrictEqual([
    [0, 2, 5],
    [1, 4],
  ]);
});

test('a dense matrix is one block', () => {
  const X = new Matrix([
    [1, 2],
    [3, 4],
  ]);

  expect(findBlocks(X.gram())).toStrictEqual([[0, 1]]);
});

test('columns linked only through a third one are one block', () => {
  // Column 0 meets column 1 on row 0, and column 1 meets column 2 on row 1.
  const X = new Matrix([
    [1, 2, 0],
    [0, 3, 4],
  ]);

  expect(findBlocks(X.gram())).toStrictEqual([[0, 1, 2]]);
});

test('orthogonal columns are independent, even when they share rows', () => {
  const X = new Matrix([
    [1, 1],
    [1, -1],
  ]);

  expect(findBlocks(X.gram())).toStrictEqual([[0], [1]]);
});

test('a single column is a block, unless it is zero', () => {
  expect(findBlocks(new Matrix([[2]]))).toStrictEqual([[0]]);
  expect(findBlocks(new Matrix([[0]]))).toStrictEqual([]);
});

test('a matrix of zeros has no block', () => {
  expect(findBlocks(Matrix.zeros(2, 2))).toStrictEqual([]);
});
