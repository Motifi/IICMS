"""Local coordinator for the registered mobility experiment. Re-enter to resume."""
from concurrent.futures import ThreadPoolExecutor
import contextlib
import datetime
import json
import os
import subprocess
import sys
import traceback

from run_mobile_study import OUT, P, ROOT, cell, freeze, read, write
from run_registered_baselines import calibrate, evaluate


@contextlib.contextmanager
def exclusive():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'local.lock').open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def status(stage, **detail):
    row = dict(stage=stage, pid=os.getpid(), time=datetime.datetime.now().astimezone().isoformat(), **detail)
    write(OUT/'status.json', row)
    with (OUT/'progress.jsonl').open('a', encoding='utf8') as stream:
        stream.write(json.dumps(row)+'\n')
    print(row, flush=True)


def run():
    with exclusive():
        status('unittest')
        with (OUT/'unittest.log').open('w', encoding='utf8') as log:
            subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'], cwd=ROOT,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        pairs = [(actor,speed) for speed in P['speeds'] for actor in ('mlp','transformer')]
        status('accept')
        with ThreadPoolExecutor(max_workers=4) as pool:
            finished = list(pool.map(lambda pair: cell('accept', *pair), pairs))
        for i in range(0, len(finished), 2):
            records = [read(record['evaluation']) for record in finished[i:i+2]]
            if records[0]['evaluation_protocol'] != records[1]['evaluation_protocol']:
                raise RuntimeError('Unpaired engineering evaluation')
        write(OUT/'engineering.json', [dict(actor=actor, speed=speed, **record)
                                      for (actor,speed), record in zip(pairs,finished)])
        status('throughput')
        throughput = OUT/'windows_workers.json'
        if not throughput.exists():
            run_dir = finished[0]['run']
            subprocess.run([sys.executable,'benchmark_mobile_workers.py','--config',run_dir+'/config.json',
                            '--out',str(throughput)],cwd=ROOT,check=True)
        measurements = read(throughput)['measurements']
        if [r['workers'] for r in measurements] != [1,2,4,8] or not all(r['matches_reference'] for r in measurements):
            raise RuntimeError('Worker scaling verification failed')
        for actor,speed in pairs:
            for lr in P['candidate_lrs']:
                status('tune', actor=actor, speed=speed, lr=lr)
                cell('tune',actor,speed,lr=lr)
        for speed in P['speeds']:
            if not (ROOT/'analysis_outputs/mobile_rssi_registered'/f'v{speed}'/'calibration/rssi_threshold_calibration.json').is_file():
                status('calibrate',speed=speed)
                calibrate(speed)
        status('freeze')
        freeze()
        # Keep formal results closed to the analysis until every method is complete.
        for seed in P['train_seeds']:
            for speed in P['speeds']:
                for actor in P['actors']:
                    status('formal',actor=actor,speed=speed,training_seed=seed)
                    cell('formal',actor,speed,seed=seed)
        for speed in P['speeds']:
            status('baseline_test',speed=speed)
            evaluate(speed)
        status('analysis')
        from analysis_mobility import main as analyze
        import shutil
        folder = OUT/'blind_records'
        folder.mkdir(exist_ok=True)
        for result in (OUT/'formal').glob('v*/*/result.json'):
            target = folder / f'{result.parent.parent.name}_{result.parent.name}.json'
            shutil.copyfile(read(result)['evaluation'],target)
        for result in (OUT/'baselines').glob('v*/*/v*.json'):
            shutil.copyfile(result,folder / f'{result.parent.parent.name}_{result.parent.name}.json')
        sys.argv = ['analysis_mobility.py',str(folder),'--out',str(OUT/'report'),'--training-curves']
        analyze()
        status('complete',report=str(OUT/'report'))


if __name__ == '__main__':
    try:
        run()
    except Exception as exc:
        with (OUT/'errors.log').open('a', encoding='utf8') as stream:
            traceback.print_exc(file=stream)
        raise
