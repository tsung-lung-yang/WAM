# Paper

    python paper/build.py               # draft, exploration numbers
    python paper/build.py --main conf   # final, needs data/conf.txt (copy of logs/confirm_outputs/clean.txt, written by scripts/confirm_morning.sh)
    cd paper && latexmk -pdf main.tex

Before submission:
1. `data/conf.txt` in place; fill the nulls in `data/facts.json` (success, latency).
2. Search `main.tex` for `pending`, `textcolor{red}` and `color{red}`.
3. Re-read every sentence that states a direction (better, about the same, most, least). The numbers update by
   themselves, the words do not. Known exploration-only wording: caching, where the probe catches as many as WAM-Guard.
4. Author opens every link in CITATIONS.md.
5. Check the sentence 'the policy usually succeeds under normal conditions' (Sec. IV) against the sanity run of the second suite or the Cosmos Policy paper.
