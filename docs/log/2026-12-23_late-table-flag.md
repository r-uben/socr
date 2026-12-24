# One model's refused table no longer costs the page another model's reading

**Defect (measured, through the page loop).** On a born-digital page with no detected table and a
garbled native layer, reading 1 authored a broken grid and was refused
(`table_structure_failed`); reading 2 was plain text, refused only for an overbar. With every
reading refused, the loop set `native_table_structure_failed` from reading 1's event.
`glyph_short_reading_may_ship` had answered yes when reading 2 was judged and answered no at
selection, so the garbled native layer shipped. Without the bar check, reading 2 shipped. The same
route existed for a reading short of one Greek letter.

**Fix.** The predicate no longer reads `native_table_structure_failed`. Every place that sets it
either requires `has_tables` (excluded by `is_structure_class`), sets `native_table_unverifiable`
or leaves `native_table_header_unattributed` set (both still excluded), or is the event route
above, where no table was detected. The kept reading still may not carry a grid.

**Other flags in the predicate.** The remaining terms are set before the page is judged, or on
routes (charts, scans) that do not reach a born-digital page's reader ladder.

**Reach on the 14-paper benchmark (691 pages).** 334 pages may ship a short reading; two of them
have a refused grid (Boissay 2023 p. 22, and p. 21 of its online appendix). Neither lost a bar, so
no shipped page was harmed.

**A missed table.** Both of those pages do print a table; the detector missed it. If that happens
on a page whose kept reading has no grid, the reading may lack the table. It ships WARNING under the
"page unaccepted" mark. Before the bar check existed the same text would have shipped as
accepted, so the bar check does not make that case worse.
