#!/bin/bash
# 10 MB sanity matrix on the full-memory build, each job a separate systemd service (runtime, CPU, memory peak reported);
# compress, then decompress in a fresh process, SHA-1 compared. Gated: 8 GB free + 7 GB per running job.
W=./work; T=$W/../train; S=$W/sanity; IN=$W/s10w
gate() { while [ $(( $(grep MemAvailable /proc/meminfo | awk '{print $2}') / 1048576 )) -lt 15 ]; do sleep 30; done; }
job() { # name core mode(c|d) input output tfw extra rctx fuse
  local n=$1 c=$2 m=$3 i=$4 o=$5 tfw=$6 x=$7 r=$8 f=$9; mkdir -p $S/$n; gate
  local envs="-E RCTX=$r"; [ -n "$x" ] && envs="$envs -E TFEXTRA=$x"; [ -n "$f" ] && envs="$envs -E FUSE=$f"
  systemd-run --user --wait --collect -q -p MemoryMax=9G -p CPUAffinity=$c -p WorkingDirectory=$S/$n $envs \
    $W/cmix_full -$m $W/dict.dic $i $o --transformer $tfw > $S/$n/run.txt 2>&1
  echo "$n $(stat -c %s $o 2>/dev/null) $(grep -E 'runtime|CPU time|Memory peak' $S/$n/run.txt | tr '\n' ' ')" >> $S/summary.txt
}
STACK='100:10,4880:20,242001:40,1081:70,1400000:220'
job c_pub 8 c $IN $S/c_pub/a.cmx $W/tf.weights "" "" "" &
sleep 60; job c_W400 9 c $IN $S/c_W400/a.cmx $T/W400_s400.tfw $T/W400q6.extra "" "" &
sleep 60; job c_W400f 10 c $IN $S/c_W400f/a.cmx $T/W400_s400.tfw $T/W400q6.extra "" 0.25 &
wait
job c_W400ctx 8 c $IN $S/c_W400ctx/a.cmx $T/W400_s400.tfw $T/W400q6.extra "$STACK" "" &
sleep 60; job d_W400 9 d $S/c_W400/a.cmx $S/d_W400/out $T/W400_s400.tfw $T/W400q6.extra "" "" &
sleep 60; job d_pub 10 d $S/c_pub/a.cmx $S/d_pub/out $W/tf.weights "" "" "" &
wait
sha1sum $IN $S/d_W400/out $S/d_pub/out >> $S/summary.txt
