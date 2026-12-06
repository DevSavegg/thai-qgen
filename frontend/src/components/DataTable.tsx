import type { ReactNode } from "react";

/** One column of a DataTable. */
export interface Column<Row> {
  /** The header words. */
  header: ReactNode;
  /** The cell content for a row. */
  cell: (row: Row, index: number) => ReactNode;
  /** True for numbers: right-aligned, tabular figures, no wrapping. */
  numeric?: boolean;
  /** Extra classes on the cells. */
  className?: string;
}

/**
 * A table that scrolls sideways on narrow screens, with column headers scoped to columns.
 *
 * @param props.columns the columns
 * @param props.rows the rows
 * @param props.rowKey a stable key per row
 * @param props.caption an accessible caption (visually hidden)
 * @param props.className extra classes on the table
 * @param props.rowId an element id per row (for hash links)
 * @return the table in its wrapper
 */
export function DataTable<Row>({
  columns,
  rows,
  rowKey,
  caption,
  className,
  rowId,
}: {
  columns: Column<Row>[];
  rows: Row[];
  rowKey: (row: Row, index: number) => string | number;
  caption?: string;
  className?: string;
  rowId?: (row: Row) => string | undefined;
}) {
  return (
    <div className="table-wrap">
      <table className={className}>
        {caption ? <caption className="visually-hidden">{caption}</caption> : null}
        <thead>
          <tr>
            {columns.map((column, index) => (
              <th key={index} scope="col" className={column.numeric ? "num" : undefined}>
                {column.header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, rowIndex) => (
            <tr key={rowKey(row, rowIndex)} id={rowId?.(row)}>
              {columns.map((column, index) => (
                <td
                  key={index}
                  className={[column.numeric ? "num" : "", column.className ?? ""].join(" ").trim() || undefined}
                >
                  {column.cell(row, rowIndex)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
