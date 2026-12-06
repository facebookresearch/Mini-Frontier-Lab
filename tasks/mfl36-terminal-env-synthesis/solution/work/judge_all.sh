#!/bin/bash
cd /root/work
for s in samples samples2 samples3; do
  snap=snap; [ $s = samples2 ] && snap=snap2; [ $s = samples3 ] && snap=snap3
  [ -d $s ] && python3 judge.py /root/work/$s /root/work/$snap /root/work/pool
done
