import type { Matrix } from 'ml-matrix';

/**
 * Splits the columns of X into independent blocks, read from XᵀX.
 *
 * - Two columns are in the same block when XᵀX has a non-zero value between
 *   them, directly or through other columns.
 * - A column whose row of XᵀX is all zeros (a column of zeros in X) is in no
 *   block.
 * - As soon as every column is in one block, the rest of XᵀX is not read.
 * @param XtX - The Gram matrix XᵀX. Only its upper triangle is read.
 * @returns The columns of each block, ascending, with the blocks ordered by
 * their first column.
 */
export function findBlocks(XtX: Matrix): number[][] {
  const nColumns = XtX.rows;
  const parents = new Int32Array(nColumns);
  for (let column = 0; column < nColumns; column++) {
    parents[column] = column;
  }
  const linked = new Uint8Array(nColumns);
  let nbBlocks = nColumns;

  for (let i = 0; i < nColumns; i++) {
    for (let j = i + 1; j < nColumns; j++) {
      if (XtX.get(i, j) === 0) continue;
      linked[i] = 1;
      linked[j] = 1;
      if (union(parents, i, j)) {
        nbBlocks--;
        if (nbBlocks === 1) return [range(nColumns)];
      }
    }
  }

  const blockOfRoot = new Int32Array(nColumns).fill(-1);
  const blocks: number[][] = [];
  for (let column = 0; column < nColumns; column++) {
    if (linked[column] === 0 && XtX.get(column, column) === 0) continue;
    const root = find(parents, column);
    if (blockOfRoot[root] === -1) {
      blockOfRoot[root] = blocks.length;
      blocks.push([]);
    }
    blocks[blockOfRoot[root]].push(column);
  }
  return blocks;
}

function find(parents: Int32Array, column: number) {
  while (parents[column] !== column) {
    parents[column] = parents[parents[column]];
    column = parents[column];
  }
  return column;
}

/**
 * Joins the blocks of two columns.
 * @param parents - The parent of each column.
 * @param a - A column.
 * @param b - Another column.
 * @returns Whether the two columns were in different blocks.
 */
function union(parents: Int32Array, a: number, b: number) {
  const rootA = find(parents, a);
  const rootB = find(parents, b);
  if (rootA === rootB) return false;
  if (rootA < rootB) {
    parents[rootB] = rootA;
  } else {
    parents[rootA] = rootB;
  }
  return true;
}

function range(length: number) {
  const values = new Array<number>(length);
  for (let i = 0; i < length; i++) values[i] = i;
  return values;
}
