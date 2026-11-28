# Proposed us-east-2 on-demand budget (USD, not a quote)

Using the [repository’s Linux EC2/gp3 assumptions](../../docs/developer/aws-rust-integration-plan.md),
not a live price or a claim about credits. Two dedicated `m7i-flex.large`, one 30 GiB gp3 root each,
730 hours/month, included IOPS/throughput. Allow one hour elapsed including setup, transfer, benchmark,
collection and teardown; request a two-hour TTL. Billable time starts at launch, not first query.

| Item | One-hour pair | Two-hour pair |
| --- | ---: | ---: |
| EC2, 2 × $0.0958/host-hour | $0.1916 | $0.3832 |
| gp3, 2 × 30 × $0.08/730 per hour | $0.0066 | $0.0132 |
| Optional two public IPv4 addresses, $0.005/address-hour | $0.0100 | $0.0200 |
| **Compute, root storage and optional public IPs** | **$0.2082** | **$0.4164** |

Loopback generates **no EC2 data-transfer charge**. Budget zero for same-AZ private-IP transfer and
same-region S3-to-EC2 transfer under standard routing; no new NAT gateway, cross-region replication or
cross-AZ paths. With approved direct private staging there need be no S3 requests or objects. For a
conservative alternative, 1 GB S3 Standard for one month at $0.023/GB-month, 100 PUT at $0.005/1K and
1,000 GET at $0.0004/1K ≈ **$0.024**. Allow up to 1 GB internet egress at $0.09/GB ≈ **$0.09** before
free allowances. Ingress assumed free. Under those limits the two-hour pair is **about $0.53**.
Request an initial **$1 operating envelope**, including setup, not unlimited retries. Billing alarms are
delayed and a TTL does not cap retained EBS/S3 or transfer. Reprice exact AZ/region, IP, transport,
retention and instance availability with the owner before provisioning.

**Later scaling, excluded above:** one coordinator plus 1, 2 and 4 workers for one hour separately =
2+3+5 = 10 node-hours. EC2 $0.958, roots ~$0.033, up to $0.050 IPv4 = **~$1.04** before transfer/S3;
two hours per layout doubles that subtotal. A five-host cluster kept up for all three hours costs 15,
not 10, node-hours. Seek a new budget and timer; use private same-AZ endpoints. Neither estimate
authorizes launching instances or reusing a teammate’s hosts.
