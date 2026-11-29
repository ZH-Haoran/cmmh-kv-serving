CFLAGS ?= -O2 -g -Wall -Wextra -Wno-unused-parameter -mavx512f -pthread
rw_interference: rw_interference.c
	$(CC) $(CFLAGS) -o $@ $< -lnuma -lm
clean:
	rm -f rw_interference
