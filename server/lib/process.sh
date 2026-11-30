# shellcheck shell=bash

process_cleanup() {
	if [[ -n ${PROCESS_BACKUP:-} && (-e $PROCESS_BACKUP || -L $PROCESS_BACKUP) &&
		! -e $PROCESS_OUTPUT && ! -L $PROCESS_OUTPUT ]]; then
		mv -T -- "$PROCESS_BACKUP" "$PROCESS_OUTPUT" || {
			warn "previous processing results are at $PROCESS_BACKUP"
			return 1
		}
	fi
	if [[ -n ${FABSIM_PROCESS_STAGE:-} ]]; then
		# shellcheck disable=SC2016
		t_sh "$FABSIM_PROCESS_STAGE" <<<'rm -rf -- "$1"' || warn "could not remove $FABSIM_PROCESS_STAGE on $(t_where)"
	fi
	cleanup_tmp
}

cmd_process() {
	local project="" run_id="" force=() tiling=() tracker=() extra=()
	while [[ $# -gt 0 ]]; do
		case "$1" in
		--run-id)
			run_id="${2:?--run-id needs a value}"
			shift 2
			;;
		--force)
			force=(--force)
			shift
			;;
		--gpu | --grid-cols | --grid-rows)
			tracker+=("$1" "${2:?tracker option needs a value}")
			shift 2
			;;
		--tiling-window-size)
			tiling+=("$1" "${2:?missing height}" "${3:?missing width}")
			shift 3
			;;
		--tiling-shift | --tiling-interp-dist)
			tiling+=("$1" "${2:?tiling option needs a value}")
			shift 2
			;;
		--)
			extra=("$@")
			break
			;;
		-*) die "unknown process option: $1" ;;
		*)
			[[ -z $project ]] || die "process accepts one project"
			project="$1"
			shift
			;;
		esac
	done
	[[ -n $project ]] || die "process needs a project directory"
	[[ $TRACKER_MODE != docker ]] || die "process supports local and ssh modes"
	[[ $TRACKER_ROLE == diffuse ]] || die "process requires TRACKER_ROLE=diffuse"
	if [[ ! -d $project && $project != /* && -n ${FABSIM_DATA_ROOT:-} ]]; then
		project="$FABSIM_DATA_ROOT/$project"
	fi
	project="$(cd -- "$project" && pwd -P)" || die "project directory not found"
	local key="${project##*/}" run
	valid_relpath "$key" || die "invalid project directory name: $key"
	run_id="${run_id:-$(utc_stamp)-$$}"
	check_run_id "$run_id"

	# Keep two process invocations from publishing into the same project concurrently.
	local lock
	exec {lock}<"$project"
	flock -n "$lock" || die "another process command is running for $project"

	local runs
	mapfile -t runs < <(discover_runs "$project")
	[[ ${#runs[@]} -gt 0 ]] || die "no <orientation>_loading/_release runs in $project"
	for run in "${runs[@]}"; do
		valid_relpath "$run" || die "invalid run directory name: $run"
	done

	local work py source target_project target_output track_source=()
	work="$(mktemp -d "$project/.fabsim-process.XXXXXXXX")"
	TMP_PATHS+=("$work")
	py="$(root_python)"
	source="$REPO_DIR/src"
	target_project="$project"
	target_output="$work/processed"
	export FABSIM_PROCESS_STAGE=""
	trap process_cleanup EXIT
	if target_is_remote; then
		require_target
		# shellcheck disable=SC2016
		FABSIM_PROCESS_STAGE="$(t_sh "$TRACKER_ROOT" <<<'mkdir -p -- "$1"; mktemp -d "$1/process.XXXXXXXX"')"
		source="$FABSIM_PROCESS_STAGE/src"
		target_project="$FABSIM_PROCESS_STAGE/capture/$key"
		target_output="$FABSIM_PROCESS_STAGE/processed"
		track_source=(--staged)
		local list
		make_tmp list
		for run in "${runs[@]}"; do
			log "== upload capture: $key/$run =="
			"$TRACKER_LOCAL_PYTHON" "$LIB_DIR/run_info.py" inputs --run "$project/$run" \
				--role diffuse --processing --out "$list" >/dev/null || die "no diffuse images in $run"
			t_push_files "$project/$run" "$list" "$target_project/$run"
		done
		printf '%s\n' fabsim/{__init__,dataset,material_package,photometric,process,ps_frames,texture_tiling,tiling}.py \
			fabsim/rig/{__init__.py,defaults/led_config.json} >"$list"
		t_push_files "$REPO_DIR/src" "$list" "$source"
	fi

	"$SELF" "${PASS_ARGS[@]}" dataset "$project" --run-id "$run_id" --no-place \
		"${force[@]}" "${tracker[@]}" "${extra[@]}"

	if target_is_remote; then
		for run in "${runs[@]}"; do
			t_put_file "$project/$run/cowtracker-results/$run_id/tracks.json" "$target_project/$run/tracks.json"
		done
	fi
	log "== photometric stereo and tiling on $(t_where) =="
	{
		printf 'set -euo pipefail\n'
		printf 'export PYTHONPATH=%q\n' "$source"
		printf '%s\n' "$(quote_words "$py" -m fabsim.process "$target_project" "$target_output" \
			--run-id "$run_id" "${track_source[@]}" "${tiling[@]}")"
	} | t_sh || die "processing failed (run id $run_id)"
	if target_is_remote; then t_pull_dir "$target_output" "$work/processed"; fi
	[[ -s $work/processed/report.json ]] || die "processing report is missing"

	for run in "${runs[@]}"; do
		RUN_DIR="$project/$run" place_tracks "$project/$run/cowtracker-results/$run_id/tracks.json" 1
	done
	local output="$project/processed"
	PROCESS_OUTPUT="$output"
	PROCESS_BACKUP="$work/previous"
	if [[ -e $output || -L $output ]]; then mv -T -- "$output" "$PROCESS_BACKUP"; fi
	mv -T -- "$work/processed" "$output" || die "could not publish $output"
	log "== open $project in Fabric Stretch Viewer > Press View =="
	log "  report: $output/report.json"
}
