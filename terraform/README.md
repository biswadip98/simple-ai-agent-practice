# Terraform: S3 bucket + EC2 instance

A private, versioned S3 bucket (`agentic-ai-for-devops-d`), and an Amazon Linux 2023 instance that can read and write it.
The instance has no inbound ports and no SSH key. You connect with SSM Session Manager.

## Use
Needs Terraform >= 1.17, a signed-in AWS CLI profile (default `default`, sign in with `aws login`),
and a default VPC in the region (default `us-west-2`).

```
cd terraform
terraform init
terraform plan -out=tfplan
terraform apply tfplan
aws ssm start-session --profile default --region us-west-2 --target "$(terraform output -raw instance_id)"
```

`start-session` also needs the AWS CLI Session Manager plugin.

Override defaults with `-var`, for example `-var="aws_region=us-east-1"`
(then change `--region` in the `start-session` command to match).

## Cost and teardown
The instance, its disk, its public IPv4 address and stored objects are billable.
Remove everything with `terraform destroy`. A bucket that still holds objects (including old
versions) is not deleted until you empty it.

## Left out to keep it simple
- Encryption settings for the bucket (S3 still applies SSE-S3 to new objects by default, and it can't be turned off)
- S3 access logging and EC2 detailed monitoring
- Private subnets (the instance is in the default VPC with a public IP)
- Remote state backend (state is a local file, so keep it safe)
