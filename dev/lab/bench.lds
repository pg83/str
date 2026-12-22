/* Pin glibc .text to a fixed page-aligned slot ahead of bench.o and libstr.a
 * so changes in bench.c, names.c, or libstr.a cannot shift glibc addresses. */
SECTIONS {
  .text.libc MAX(ALIGN(4096), 0x280000) : ALIGN(4096) {
    *libc.a:*(.text .text.*)
    *libm*.a:*(.text .text.*)
    . = ALIGN(4096);
  }
  .text.sz : ALIGN(4096) {
    *libsz.a:*(.text .text.*)
    . = ALIGN(4096);
  }
} INSERT BEFORE .text;
