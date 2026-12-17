import { Matrix } from 'ml-matrix';

import { activeSet } from './activeSet.ts';
import { findBlocks } from './util/findBlocks.ts';

export interface SolveByBlocksOptions {
  /**
   * Maximum number of iterations, given in full to each block.
   */
  maxIterations: number;
  /**
   * Largest gradient accepted for a variable held at 0.
   */
  gradientTolerance: number;
  /**
   * Called with the whole K after the initial guess and after each step.
   * - The blocks advance together: step i holds step i of every block, or
   *   its last one when the block needed fewer steps.
   * - K is reused from one call to the next: clone it to keep it.
   * - The last call receives the final K.
   * @default undefined
   */
  onStep?: (K: Matrix) => void;
}

/**
 * Solves min ‖X·K − Y‖ with K ≥ 0 from XᵀX and XᵀY, one independent block of
 * columns of X at a time.
 *
 * - Each block is a problem of its own, with the full `maxIterations`.
 * - A column of zeros in X gets 0.
 * - When XᵀX is a single block, it is solved as a whole.
 * @param XtX - The Gram matrix XᵀX.
 * @param XtY - The matrix XᵀY.
 * @param options - The resolved options of `fcnnls`.
 * @returns K, with one row per column of X and one column per column of Y.
 */
export function solveByBlocks(
  XtX: Matrix,
  XtY: Matrix,
  options: SolveByBlocksOptions,
): Matrix {
  const { maxIterations, gradientTolerance, onStep } = options;
  const blocks = findBlocks(XtX);
  if (blocks.length === 1 && blocks[0].length === XtX.rows) {
    return activeSet(XtX, XtY, { maxIterations, gradientTolerance, onStep });
  }

  const K = Matrix.zeros(XtX.rows, XtY.columns);
  const blockSteps: Matrix[][] = [];
  for (const block of blocks) {
    const steps: Matrix[] = [];
    const blockK = activeSet(
      XtX.selection(block, block),
      XtY.subMatrixRow(block),
      {
        maxIterations,
        gradientTolerance,
        onStep: onStep && ((stepK) => steps.push(stepK.clone())),
      },
    );
    setBlockRows(K, block, blockK);
    blockSteps.push(steps);
  }
  if (onStep) replaySteps(blocks, blockSteps, K, onStep);
  return K;
}

/**
 * Calls `onStep` with the whole K at each step, all blocks advancing together.
 * - A column of X in no block stays at 0.
 * - There is always at least one step, the initial guess.
 * @param blocks - The columns of X in each block.
 * @param blockSteps - The K of each block, after each of its steps.
 * @param K - The final K, for its size.
 * @param onStep - Receives the whole K at each step.
 */
function replaySteps(
  blocks: number[][],
  blockSteps: Matrix[][],
  K: Matrix,
  onStep: (K: Matrix) => void,
) {
  let nbSteps = 1;
  for (const steps of blockSteps) {
    nbSteps = Math.max(nbSteps, steps.length);
  }
  const stepK = Matrix.zeros(K.rows, K.columns);
  for (let step = 0; step < nbSteps; step++) {
    for (let index = 0; index < blocks.length; index++) {
      const steps = blockSteps[index];
      // A block that needed fewer steps stays at its final K.
      if (step < steps.length) setBlockRows(stepK, blocks[index], steps[step]);
    }
    onStep(stepK);
  }
}

/**
 * Copies the rows of a block's K to their rows in the whole K.
 * @param K - The whole K, modified in place.
 * @param block - The columns of X in the block.
 * @param blockK - The K of the block.
 */
function setBlockRows(K: Matrix, block: number[], blockK: Matrix) {
  for (let i = 0; i < block.length; i++) {
    for (let j = 0; j < K.columns; j++) {
      K.set(block[i], j, blockK.get(i, j));
    }
  }
}
