import type { Matrix } from 'ml-matrix';

import { setDifference } from './util/setDifference.ts';

/**
 * Checks whether the solution has converged
 * {@link OptimalityParams} for a description.
 * @param options
 * @param options.iter
 * @param options.maxIter
 * @param options.XtX
 * @param options.XtY
 * @param options.Fset
 * @param options.Pset
 * @param options.W
 * @param options.K
 * @param options.l
 * @param options.D
 * @param options.gradientTolerance
 * @returns Pset, Fset, W
 */
export function optimality({
  iter,
  maxIter,
  XtX,
  XtY,
  Fset,
  Pset,
  W,
  K,
  l,
  D,
  gradientTolerance,
}: OptimalityParams) {
  if (iter === maxIter) {
    throw new Error(
      'Maximum number of iterations exceeded. You may try to gradually increase the option.gradientTolerance.',
    );
  }

  // Check solution for optimality
  const V = XtY.subMatrixColumn(Fset).subtract(
    XtX.mmul(K.subMatrixColumn(Fset)),
  );
  for (let j = 0; j < Fset.length; j++) {
    // for the "negative" columns, we set the new gradient.
    W.setColumn(Fset[j], V.subMatrixColumn([j]));
  }
  // A membership mask over the passive set costs one pass instead of the
  // O(l * |Pset|) scans that setDifference and Array.includes perform, and it
  // lets the gradient maximum be read straight out of W with no allocation.
  const inPset = new Uint8Array(l);
  const Jset: number[] = [];
  for (const colIndex of Fset) {
    const passive = Pset[colIndex];
    inPset.fill(0);
    for (const row of passive) {
      inPset[row] = 1;
    }
    // Stays -Infinity when the passive set covers every row, which is the
    // saturated case that used to be tested as `notPset.length === 0`.
    let maxGradient = -Infinity;
    for (let i = 0; i < l; i++) {
      if (inPset[i] === 1) continue;
      const value = W.get(i, colIndex);
      if (value > maxGradient) maxGradient = value;
    }
    if (maxGradient <= gradientTolerance) Jset.push(colIndex);
  }
  Fset = setDifference(Fset, Jset);

  // For non-optimal solutions, add the appropriate variables to Pset
  if (Fset.length > 0) {
    for (const colIndex of Fset) {
      const passive = Pset[colIndex];
      for (const row of passive) {
        W.set(row, colIndex, -Infinity);
      }
      let best = W.get(0, colIndex);
      let bestRow = 0;
      for (let i = 1; i < l; i++) {
        const value = W.get(i, colIndex);
        if (value > best) {
          best = value;
          bestRow = i;
        }
      }
      passive.push(bestRow);
    }
    for (const colIndex of Fset) {
      D.setColumn(colIndex, K.getColumn(colIndex));
      // Only a column just appended to can be out of order; the splices in the
      // feasibility loop preserve it, and initialisation builds it ascending.
      Pset[colIndex].sort((a, b) => a - b);
    }
  }
  return { Pset, Fset, W };
}

/**
 * @param iter - current iteration
 * @param maxIter - maximum number of iterations, @default 3 times the number of columns of X
 * @param XtX - Gram matrix
 * @param XtY
 * @param Fset - Columns to be optimized (active), it stores indices of columns with negative values
 * @param Pset - Subset of matrix K with positive values (indices)
 * @param W - Gradient Matrix
 * @param K - Coefficients Matrix
 * @param l - Number of columns of X
 * @param D - K clone
 * @param gradientTolerance - Control over the optimality of the solution; applied over the largest gradient value of all. @default 1e-5.
 */
interface OptimalityParams {
  iter: number;
  Pset: number[][];
  Fset: number[];
  W: Matrix;
  XtX: Matrix;
  XtY: Matrix;
  K: Matrix;
  D: Matrix;
  l: number;
  maxIter: number;
  gradientTolerance: number;
}
