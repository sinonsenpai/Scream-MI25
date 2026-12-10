#!/bin/bash
# Apply the MI25s' power limits and their fans' fixed speeds (needs root; run at boot by mi25-cooling.service).
#   mi25-cooling.sh             apply
#   mi25-cooling.sh --dry-run   show what would be set, change nothing (no root needed)
#
# Settled on 2026-12-07 with two 10-minute stress runs of both cards together:
# card 03 held 59 C edge, card 08 65 C. Edit the values below when the cooling changes.

# card PCI address -> power limit in watts (0-260; 260 is the card's own default)
declare -A CAP=( [0000:03:00.0]=175 [0000:08:00.0]=165 )
# nct6793 fan header -> fixed PWM, 0-255 (255 = 100%): fan3 cools card 03, fan5 cools card 08
declare -A FAN=( [3]=140 [5]=175 )

set -u
dry=0
[ "${1:-}" = --dry-run ] && dry=1
say() { echo "mi25-cooling: $*"; }
put() {   # put <value> <file>
    if [ $dry -eq 1 ]; then say "would write $1 to $2"; return 0; fi
    echo "$1" > "$2" 2>/dev/null || { say "FAILED to write $1 to $2"; return 1; }
}

# at boot the GPU driver and the fan chip's driver can come up after this unit starts: wait up to 60 s for both
wait_for() { local i; for i in $(seq 1 60); do eval "$1" && return 0; sleep 1; done; return 1; }
chip_dir() { local n; for n in /sys/class/hwmon/hwmon*/name; do [ "$(cat "$n" 2>/dev/null)" = nct6793 ] && dirname "$n" && return 0; done; return 1; }

bad=0
for addr in "${!CAP[@]}"; do
    dev=/sys/bus/pci/devices/$addr
    if ! wait_for "ls -d $dev/hwmon/hwmon* >/dev/null 2>&1"; then say "card $addr: no sensors after 60 s (not present, or off the bus)"; bad=1; continue; fi
    if [ "$(od -An -tx1 -N4 "$dev/config" | tr -d ' ')" != 02106068 ]; then say "card $addr: PCI header unreadable (off the bus): skipped"; bad=1; continue; fi
    # keep the card powered: after runtime power-off (BOCO) card 03's resumes failed (psp UNLOAD_TA 0x117)
    # and the next engine load page-faulted and left the card unable to take register writes (2026-12-08)
    put on "$dev/power/control" || bad=1
    h=$(ls -d "$dev"/hwmon/hwmon* | head -1)
    w=${CAP[$addr]}
    put $((w * 1000000)) "$h/power1_cap" || { bad=1; continue; }
    [ $dry -eq 1 ] || say "card $addr: power limit $(( $(cat "$h/power1_cap") / 1000000 )) W"
done

if ! wait_for chip_dir >/dev/null; then
    say "fan chip nct6793 not found after 60 s: fans left as they are"; bad=1
else
    c=$(chip_dir)
    for i in "${!FAN[@]}"; do
        put 1 "$c/pwm${i}_enable" && put "${FAN[$i]}" "$c/pwm$i" || { bad=1; continue; }
        [ $dry -eq 1 ] || say "fan$i: pwm $(cat "$c/pwm$i") ($(( $(cat "$c/pwm$i") * 100 / 255 ))%), $(cat "$c/fan${i}_input") RPM"
    done
fi
exit $bad
