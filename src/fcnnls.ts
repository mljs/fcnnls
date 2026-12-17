import { Matrix } from 'ml-matrix';

import { solveByBlocks } from './solveByBlocks.ts';
import { getRSE } from './util/index.ts';

export interface FcnnlsOptions<T extends boolean | undefined> {
  /**
   * Maximum number of iterations. Each independent block of X gets the whole budget.
   * @default 3 times the number of columns of X
   */
  maxIterations?: number;
  /**
   * Larger values (like 1e-4) could help if the number of iterations is exceeded. For most cases, lower values should also be fine.
   * @default 1e-5
   */
  gradientTolerance?: number;
  /**
   * Output the root squared error for each column of Y a well as the matrix K.
   * @default false
   */
  info?: T;
  /**
   * @default true. (The actual value is undefined.) `false` will add a column of ones to the left of X.
   */
  interceptAtZero?: boolean;
}

/**
 * Fast Combinatorial Non-negative Least Squares with multiple Right Hand Side
 *
 * - Groups of columns of X that are orthogonal to each other (for example,
 *   sharing no non-zero row) are solved separately. This is much faster on a
 *   sparse X.
 * - A column of zeros gets 0.
 * @param X - The data/input/predictors matrix
 * @param Y - The response matrix
 * @param options - {@link FcnnlsOptions}
 * @returns By default, the object with the matrix of coefficients K. Please see {@link FcnnlsOutput} for more information.
 */
export function fcnnls(
  X: Matrix | number[][],
  Y: Matrix | number[] | number[][],
  options?: FcnnlsOptions<false | undefined>,
): KOnly;
export function fcnnls(
  X: Matrix | number[][],
  Y: Matrix | number[] | number[][],
  options?: FcnnlsOptions<true>,
): KAndInfo;
export function fcnnls<T extends boolean | undefined>(
  X: Matrix | number[][],
  Y: Matrix | number[] | number[][],
  options?: FcnnlsOptions<T>,
): KAndInfo | KOnly;
export function fcnnls<T extends boolean | undefined>(
  X: Matrix | number[][],
  Y: Matrix | number[] | number[][],
  options: FcnnlsOptions<T> = {},
) {
  X = Matrix.checkMatrix(X);
  Y = Matrix.checkMatrix(Y);

  // only in the case they explicitly set it false.
  if (options.interceptAtZero === false) {
    X = Matrix.ones(X.rows, X.columns + 1).setSubMatrix(X, 0, 1);
  }
  const {
    maxIterations = X.columns * 3,
    gradientTolerance = 1e-5,
    info = false,
  } = options;

  if (X.rows !== Y.rows) throw new Error('ERROR: matrix size not compatible');

  // pre-computes part of pseudo-inverse. XtX is the symmetric Gram matrix XᵀX;
  // gram() computes this bit-identically to Xt.mmul(X) but only fills the upper
  // triangle, skips zeros and never materializes the transpose, so it is much
  // faster on the sparse predictor matrices common here. transposeMultiply()
  // applies the same trick to XᵀY.
  const XtX = X.gram();
  const XtY = X.transposeMultiply(Y);

  if (!info) {
    return { K: solveByBlocks(XtX, XtY, { maxIterations, gradientTolerance }) };
  }
  // Each getRSE call runs a full X·K product, so it is only done for `info`.
  const rse: number[][] = [];
  const K = solveByBlocks(XtX, XtY, {
    maxIterations,
    gradientTolerance,
    onStep: (stepK) => rse.push(getRSE({ X, K: stepK, Y }).to1DArray()),
  });
  return { K, info: { iterations: rse.length, rse } };
}

export interface Info {
  /**
   * Root squared error after each step: one row per step, one value per column of Y.
   * - The first row is the initial guess, the last row is the final K.
   * - Independent blocks of X advance together: row i holds step i of every block, or its last step when the block needed fewer.
   */
  rse: number[][];
  /**
   * The number of times K was calculated (it accounts for the OLS guess of `K`, and will be `maxIterations + 1` when maxIterations is reached)
   */
  iterations: number;
}
export type FcnnlsOutput = KAndInfo | KOnly;
export interface KAndInfo {
  K: Matrix;
  info: Info;
}
export interface KOnly {
  K: Matrix;
}
