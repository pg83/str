/* FreeBSD's <sys/cdefs.h> for the stand's build on musl, which has none:
   strlcat.c, strncat.c, strpbrk.c and strsep.c include it and use nothing
   of it (lab.py defines the __weak_reference they would). */
