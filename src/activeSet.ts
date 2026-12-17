import { Matrix } from 'ml-matrix';

import { cssls } from './cssls.ts';
import { initialisation } from './initialisation.ts';
import { optimality } from './optimality.ts';
import { selection } from './util/index.ts';

export interface ActiveSetOptions {
  /**
   * Maximum number of iterations.
   */
  maxIterations: number;
  /**
   * Largest gradient accepted for a variable held at 0.
   */
  gradientTolerance: number;
  /**
   * Called with K after the initial guess and after each step.
   * - K is the matrix being solved: clone it to keep it.
   * - The last call receives the final K.
   * @default undefined
   */
  onStep?: (K: Matrix) => void;
}

/**
 * Solves min ‖X·K − Y‖ with K ≥ 0 from XᵀX and XᵀY, by the active-set
 * algorithm of FC-NNLS.
 * @param XtX - The Gram matrix XᵀX.
 * @param XtY - The matrix XᵀY.
 * @param options - The resolved options of `fcnnls`.
 * @returns K, with one row per column of X and one column per column of Y.
 */
export function activeSet(
  XtX: Matrix,
  XtY: Matrix,
  options: ActiveSetOptions,
): Matrix {
  const { maxIterations, gradientTolerance, onStep } = options;
  const nColsX = XtX.rows;
  const nColsY = XtY.columns;

  const init = initialisation({ XtX, XtY, nColsX, nColsY });
  let { iter, W, Pset, Fset } = init;
  const K = init.K;
  const D = K.clone();

  // The OLS result, with its negative values set to 0.
  onStep?.(K);

  // Active set algorithm for NNLS main loop
  while (Fset.length > 0) {
    // Solves for the passive variables (uses subroutine below)
    let L = cssls({
      XtX,
      XtY: XtY.subMatrixColumn(Fset),
      Pset: selection(Pset, Fset),
      nColsX,
      nColsY: Fset.length,
    });
    for (let i = 0; i < nColsX; i++) {
      for (let j = 0; j < Fset.length; j++) {
        K.set(i, Fset[j], L.get(i, j));
      }
    }

    // Finds any infeasible solutions
    const infeasIndex: number[] = [];
    for (let j = 0; j < Fset.length; j++) {
      for (let i = 0; i < nColsX; i++) {
        if (L.get(i, j) < 0) {
          infeasIndex.push(j);
          break;
        }
      }
    }
    let Hset = selection(Fset, infeasIndex);

    // Makes infeasible solutions feasible (standard NNLS inner loop)
    if (Hset.length > 0) {
      let m = Hset.length;
      const alpha = Matrix.ones(nColsX, m);

      while (m > 0 && iter < maxIterations) {
        iter++;

        alpha.mul(Infinity);

        // Finds indices of negative variables in passive set
        const hRowColIdx: [number[], number[]] = [[], []]; // Indexes work in pairs, each pair reprensents a single element, first array is row index, second array is column index
        const negRowColIdx: [number[], number[]] = [[], []]; // Same as before
        for (let j = 0; j < m; j++) {
          for (const item of Pset[Hset[j]]) {
            if (K.get(item, Hset[j]) < 0) {
              hRowColIdx[0].push(item); // i
              hRowColIdx[1].push(j);
              negRowColIdx[0].push(item); // i
              negRowColIdx[1].push(Hset[j]);
            } // Compared to matlab, here we keep the row/column indexing (we are not taking the linear indexing)
          }
        }

        for (let k = 0; k < hRowColIdx[0].length; k++) {
          // could be hRowColIdx[1].length as well
          alpha.set(
            hRowColIdx[0][k],
            hRowColIdx[1][k],
            D.get(negRowColIdx[0][k], negRowColIdx[1][k]) /
              (D.get(negRowColIdx[0][k], negRowColIdx[1][k]) -
                K.get(negRowColIdx[0][k], negRowColIdx[1][k])),
          );
        }

        let alphaMin: number[] | Matrix = [];
        const minIdx: number[] = [];
        for (let j = 0; j < m; j++) {
          alphaMin[j] = alpha.minColumn(j);
          minIdx[j] = alpha.minColumnIndex(j)[0];
        }

        alphaMin = Matrix.rowVector(alphaMin);
        for (let i = 0; i < nColsX; i++) {
          alpha.setSubMatrix(alphaMin, i, 0);
        }

        let E = new Matrix(nColsX, m);
        E = D.subMatrixColumn(Hset).subtract(
          alpha
            .subMatrix(0, nColsX - 1, 0, m - 1)
            .mul(D.subMatrixColumn(Hset).subtract(K.subMatrixColumn(Hset))),
        );
        for (let j = 0; j < m; j++) {
          D.setColumn(Hset[j], E.subMatrixColumn([j]));
        }

        const idx2zero = [minIdx, Hset];
        for (let k = 0; k < m; k++) {
          D.set(idx2zero[0][k], idx2zero[1][k], 0);
        }

        for (let j = 0; j < m; j++) {
          Pset[Hset[j]].splice(Pset[Hset[j]].indexOf(minIdx[j]), 1);
        }

        L = cssls({
          XtX,
          XtY: XtY.subMatrixColumn(Hset),
          Pset: selection(Pset, Hset),
          nColsX,
          nColsY: m,
        });
        for (let j = 0; j < m; j++) {
          K.setColumn(Hset[j], L.subMatrixColumn([j]));
        }

        Hset = [];
        for (let j = 0; j < K.columns; j++) {
          for (let i = 0; i < nColsX; i++) {
            if (K.get(i, j) < 0) {
              Hset.push(j);

              break;
            }
          }
        }
        m = Hset.length;

        onStep?.(K);
      }
    }
    if (Hset.length === 0 || iter === maxIterations) {
      onStep?.(K);
    }

    const newParam = optimality({
      iter,
      maxIter: maxIterations,
      XtX,
      XtY,
      Fset,
      Pset,
      W,
      K,
      l: nColsX,
      D,
      gradientTolerance,
    });
    Pset = newParam.Pset;
    Fset = newParam.Fset;
    W = newParam.W;
  }
  return K;
}
