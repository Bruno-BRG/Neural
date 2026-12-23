# Publicar o site em uma VPS

Você precisa de:

- uma VPS com Linux e [Docker](https://docs.docker.com/engine/install/);
- um domínio ou subdomínio, por exemplo `neural.seudominio.com`, com um registro DNS do tipo **A** que
  aponta para o IP da VPS. O notebook só envia a chave por HTTPS, e o certificado precisa do domínio.

## 1. Copie o código para a VPS

O repositório é privado. No seu computador, na pasta do projeto:

```bash
git archive --format=tar.gz -o neural.tar.gz HEAD
scp neural.tar.gz usuario@IP-DA-VPS:
```

Na VPS:

```bash
mkdir -p ~/neural && tar xzf neural.tar.gz -C ~/neural && cd ~/neural
```

## 2. Configure

Crie o arquivo `.env` na pasta `~/neural`:

```bash
echo "DOMINIO=neural.seudominio.com" > .env
echo "NEURAL_INVITE=$(openssl rand -hex 8)" >> .env
cat .env      # guarde o código de convite
```

## 3. Ligue

**Se a VPS ainda não tem um servidor web**, use o HTTPS automático (Caddy). As portas 80 e 443 precisam
estar livres e abertas no firewall:

```bash
docker compose --profile https up -d --build
```

**Se a VPS já usa nginx**, ligue só o site:

```bash
docker compose up -d --build
```

Crie `/etc/nginx/sites-available/neural`, ative com um link em `sites-enabled` e recarregue o nginx:

```nginx
server {
    listen 80;
    server_name neural.seudominio.com;
    client_max_body_size 30m;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $remote_addr;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_buffering off;
        proxy_read_timeout 120s;
    }
}
```

Depois, `sudo certbot --nginx -d neural.seudominio.com` cria o certificado.

## 4. Confira

```bash
curl https://neural.seudominio.com/saude      # {"ok": true}
```

Abra o endereço, crie a sua conta com o código de convite, crie uma chave e baixe o notebook do Colab.

## Manutenção

Execute na pasta `~/neural`. Se você usa o Caddy, mantenha `--profile https`.

| Tarefa | Comando |
|---|---|
| Ver o log | `docker compose logs -f site` |
| Atualizar | copie o código de novo (passo 1) e repita o passo 3; os dados ficam |
| Senha nova | `docker compose exec site python -m neural.hub reset USUARIO` |
| Cópia dos dados | `docker compose exec site python -c "import sqlite3; sqlite3.connect('/data/neural.db').execute(\"VACUUM INTO '/data/copia.db'\")" && docker compose cp site:/data/copia.db . && docker compose exec site rm /data/copia.db` |

`docker compose down` desliga o site e guarda os dados. **Não use `down -v`**: essa opção apaga as contas
e os treinos.
