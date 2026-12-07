# Code execution

Task:
A room is booked for 120 minutes. Setup is 20 minutes and cleanup is 15. Of the time that remains, arrival is 15 minutes and a question period is 15 minutes. The rest is the swap. Return the start and end minute of each block and check that the blocks sum to 120.

```
setup, arrival, questions, cleanup = 20, 15, 15, 15
swap = 120 - (setup + arrival + questions + cleanup)  # 55
blocks = [
    (0, 20, "setup"),
    (20, 35, "arrival"),
    (35, 90, "swap"),
    (90, 105, "questions"),
    (105, 120, "cleanup"),
]
assert sum(end - start for start, end, _name in blocks) == 120
```

The blocks sum to 120. The swap is 55 minutes, from minute 35 to minute 90.
