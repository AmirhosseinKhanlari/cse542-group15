# Running the update experiments on AWS

Goal: rerun the local update experiments on an EC2 instance from versioned inputs in S3, check that the
results match the local reference exactly, and measure what each update strategy costs.

The classifier may still change (see [next steps](../plans/next-steps.md)). Everything here takes the
model and data as inputs, so a new frozen model means uploading new inputs and rerunning one command
(about an hour and a few dollars). Report final cost numbers only from the frozen setup.

## What it costs (us-east-2, on-demand, checked 2026-11-21)

| Item | Price | Expected use | Cost |
| --- | --- | --- | --- |
| EC2 c6i.2xlarge (8 vCPU, 16 GiB) | $0.34/h (spot about $0.15/h) | about 5 h including setup | about $1.70 |
| S3 Standard | $0.023 per GB-month; same-region transfer to EC2 free | about 3 GB | about $0.07 per month |
| EBS root volume, 30 GB gp3 | about $0.08 per GB-month | a few days | under $0.10 |

Set an AWS Budget alert at $10 before starting. The free-tier t3.micro (1 GiB) cannot run these
experiments: step 2 peaks at about 4.2 GiB.

## 1. One-time setup (AWS console)

1. **Budget:** Billing and Cost Management > Budgets > create a $10 cost budget with an email alert.
2. **Bucket:** S3 > Create bucket, e.g. `cse542-g15` in `us-east-2` (Ohio); launch the instance in the same region; keep "Block all public access" on.
3. **Role for the instance:** IAM > Roles > Create role > trusted entity "EC2". Attach an inline
   policy that allows only this bucket:

   ```json
   {"Version": "2012-10-17", "Statement": [
     {"Effect": "Allow", "Action": ["s3:ListBucket"], "Resource": "arn:aws:s3:::cse542-g15"},
     {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"], "Resource": "arn:aws:s3:::cse542-g15/*"}]}
   ```

   Name it `cse542-drift-ec2`. No access keys go on the instance.
4. **Your own CLI access** (for uploading from your laptop): install the AWS CLI and run `aws configure`
   with an IAM user's keys (not the root account's), or use `aws configure sso`.

## 2. Upload the inputs (from your laptop, repository root)

The inputs are Git-ignored; get them from the person who froze the model. `check_data.sh` refuses a
dataset that differs from the one the app groups were built from.

```sh
sha256sum data-cleaning/output/flows_sorted.parquet results/app_disjoint.joblib \
  | sed 's#  .*/#  #' > SHA256SUMS
aws s3 cp data-cleaning/output/flows_sorted.parquet s3://cse542-g15/inputs/v3/
aws s3 cp results/app_disjoint.joblib s3://cse542-g15/inputs/v3/
aws s3 cp SHA256SUMS s3://cse542-g15/inputs/v3/
# optional, for step 2's "initial thresholds equal the v3 baseline" check:
aws s3 cp results/mixed_replay_20261120_v3_clean/thresholds.json s3://cse542-g15/inputs/v3/

# The code, as a Git bundle: the instance needs no GitHub token, and runs record the commit.
git bundle create repo.bundle HEAD main
aws s3 cp repo.bundle s3://cse542-g15/code/
```

On Windows, run these in Git Bash (for `sha256sum` and `sed`), or in PowerShell use
`Get-FileHash -Algorithm SHA256` and write `SHA256SUMS` as `<lowercase hash>  <file name>` lines.

## 3. Launch the instance

EC2 > Launch instance:

- AMI: Ubuntu Server 24.04 LTS (x86_64); type `c6i.2xlarge`; storage 30 GB gp3.
- Advanced details: IAM instance profile `cse542-drift-ec2`; **Shutdown behavior: Terminate**.
- Key pair for SSH, or no key and connect with EC2 Instance Connect / Session Manager.
- Optional: "Request Spot Instances" (about half the price; the run may be interrupted, rerun if so).

Then, on the instance:

```sh
sudo apt-get update && sudo apt-get install -y python3-venv unzip
curl -s https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip -o awscli.zip && unzip -q awscli.zip && sudo ./aws/install
aws s3 cp s3://cse542-g15/code/repo.bundle . && git clone -q repo.bundle cse542-group15 && cd cse542-group15
python3 -m venv .venv && . .venv/bin/activate && pip install -q -r requirements.txt
```

## 4. Run

```sh
export BUCKET=cse542-g15
scripts/aws_run.sh smoke                    # minutes: inputs, hashes, check_data.sh, test.sh
tmux new -s run                             # keeps running if SSH drops
SHUTDOWN=1 scripts/aws_run.sh all           # about 1-1.5 h; uploads results, then powers off (terminates)
```

`aws_run.sh` writes `results/aws_<instance>_<stamp>/` with `run.log`, every experiment's snapshot,
`cost.md` and the input hashes, and syncs it to `s3://$BUCKET/results/...`. For a spot instance, pass its
price: `PRICE_PER_HOUR=0.15 scripts/aws_run.sh all`.

## 5. Check and report

```sh
aws s3 sync s3://cse542-g15/results/aws_c6i.2xlarge_<stamp> results/aws_c6i.2xlarge_<stamp>
scripts/compare.sh results/alarm_policy_20261120_final results/aws_c6i.2xlarge_<stamp>/experiments/step2
python3 scripts/aws_cost.py results/aws_c6i.2xlarge_<stamp> --price-per-hour 0.34 --instance c6i.2xlarge \
    --minutes-per-investigation 15 --analyst-per-hour 50 --plot cost.png
```

- **Reproducibility:** `compare.sh` ignores timings and provenance; matching results mean the cloud run
  reproduces the local reference on a different machine.
- **Cost:** compute cost is training seconds / 3600 × hourly price, the marginal cost of updates on a
  running instance. The analyst cost per investigation (minutes, hourly rate) is a **placeholder
  assumption**; state it next to any total.

## Do not leave anything running

- Confirm in EC2 > Instances that the instance is **terminated** (stopped instances still pay for EBS),
  and in EC2 > Volumes that no volume is left.
- No NAT gateway and no Elastic IP are needed; use the default VPC.
- Delete the bucket's contents when the project ends, or keep only `results/`.
