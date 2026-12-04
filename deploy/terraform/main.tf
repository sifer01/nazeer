# Installs the Helm chart into an existing cluster, by default a local one made with `kind create cluster --name nazeer`.
terraform {
  required_version = ">= 1.9"
  required_providers {
    helm       = { source = "hashicorp/helm", version = "~> 3.0" }
    kubernetes = { source = "hashicorp/kubernetes", version = "~> 2.38" }
    random     = { source = "hashicorp/random", version = "~> 3.7" }
  }
}

variable "kubeconfig" {
  type    = string
  default = "~/.kube/config"
}

variable "context" {
  type    = string
  default = "kind-nazeer"
}

variable "image_tag" {
  type    = string
  default = "local"
}

variable "observability" {
  type    = bool
  default = true
}

provider "kubernetes" {
  config_path    = var.kubeconfig
  config_context = var.context
}

provider "helm" {
  kubernetes = {
    config_path    = var.kubeconfig
    config_context = var.context
  }
}

resource "kubernetes_namespace" "nazeer" {
  metadata {
    name = "nazeer"
  }
}

# Kept in Terraform state, which is therefore secret and ignored by Git.
resource "random_password" "database" {
  length  = 32
  special = false
}

resource "helm_release" "nazeer" {
  name      = "nazeer"
  namespace = kubernetes_namespace.nazeer.metadata[0].name
  chart     = "${path.module}/../helm/nazeer"
  timeout   = 600
  atomic    = true

  values = [yamlencode({
    image         = { tag = var.image_tag }
    observability = { enabled = var.observability }
  })]

  set_sensitive = [{
    name  = "postgres.password"
    value = random_password.database.result
  }]
}

output "open" {
  value = "kubectl --context ${var.context} -n nazeer port-forward service/nazeer 8000:8000"
}
