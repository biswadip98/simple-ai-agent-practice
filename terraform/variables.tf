variable "aws_profile" {
  description = "Local AWS CLI profile used to authenticate"
  type        = string
  default     = "default"
}

variable "aws_region" {
  description = "AWS region to deploy into"
  type        = string
  default     = "us-west-2"
}

variable "bucket_name" {
  description = "Globally unique name of the S3 bucket"
  type        = string
  default     = "agentic-ai-for-devops-d"

  validation {
    condition     = can(regex("^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$", var.bucket_name))
    error_message = "Bucket name must be 3-63 lowercase letters, digits, dots, or hyphens, starting and ending with a letter or digit."
  }
}

variable "environment" {
  description = "Target deployment environment"
  type        = string
  default     = "dev"

  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "Environment must be dev, staging, or prod."
  }
}

variable "instance_type" {
  description = "EC2 instance type (x86_64, to match the AMI)"
  type        = string
  default     = "t3.micro"

  validation {
    condition     = contains(["t3.micro", "t3.small", "t3.medium"], var.instance_type)
    error_message = "Instance type must be t3.micro, t3.small, or t3.medium."
  }
}

variable "project_name" {
  description = "Project name, used in resource names and tags"
  type        = string
  default     = "simple-ai-agent"

  validation {
    condition     = can(regex("^[a-z0-9][a-z0-9-]{1,29}$", var.project_name))
    error_message = "Project name must be 2-30 lowercase letters, digits, or hyphens, and not start with a hyphen."
  }
}
