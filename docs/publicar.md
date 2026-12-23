# Publicar o site em uma VPS

## Com Coolify

O Coolify cuida do HTTPS. Use só o `Dockerfile`, e não o `compose.yaml`: ele ocupa a porta 8000 da VPS,
que o painel do Coolify usa.

1. No DNS, crie um registro do tipo **A** de `neural.seudominio.com` para o IP da VPS.
2. No Coolify, crie um recurso do tipo **Private Repository (with GitHub App)** ou **Deploy Key** e
   escolha este repositório e o branch.
3. Configure:

   | Campo | Valor |
   |---|---|
   | Build Pack | `Dockerfile` |
   | Ports Exposes | `8000` |
   | Domains | `https://neural.seudominio.com` |
   | Port Mappings | vazio |

4. Em **Persistent Storage**, adicione um **Volume Mount** com destino `/data`. Sem ele, cada deploy apaga
   as contas e os treinos. Não use uma pasta da VPS (bind mount): o site não teria permissão de escrita.
5. Em **Environment Variables**, crie `NEURAL_INVITE` com um código longo. É ele que permite criar conta.
6. Clique em **Deploy**. Depois abra `https://neural.seudominio.com/saude`: a resposta é `{"ok": true}`.

A imagem já tem um teste de saúde, então não é preciso configurar outro. Um treino ligado durante um
deploy continua e se conecta de novo sozinho. Se a tela não atualizar ao vivo, desligue **Gzip** em
**Advanced** e faça o deploy de novo.

Para trocar uma senha, abra o **Terminal** do recurso: `python -m neural.hub reset USUARIO`.

## Sem Coolify

Você precisa de:

- uma VPS com Linux e [Docker](https://docs.docker.com/engine/install/);
- um domínio ou subdomínio, por exemplo `neural.seudominio.com`, com um registro DNS do tipo **A** que
  aponta para o IP da VPS. O notebook só envia a chave por HTTPS, e o certificado precisa do domínio.

### 1. Copie o código para a VPS

O repositório é privado. No seu computador, na pasta do projeto:

```bash
git archive --format=tar.gz -o neural.tar.gz HEAD
scp neural.tar.gz usuario@IP-DA-VPS:
```

Na VPS:

```bash
mkdir -p ~/neural && tar xzf neural.tar.gz -C ~/neural && cd ~/neural
```

### 2. Configure

Crie o arquivo `.env` na pasta `~/neural`:

```bash
echo "DOMINIO=neural.seudominio.com" > .env
echo "NEURAL_INVITE=$(openssl rand -hex 8)" >> .env
cat .env      # guarde o código de convite
```

### 3. Ligue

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

### 4. Confira

```bash
curl https://neural.seudominio.com/saude      # {"ok": true}
```

Abra o endereço, crie a sua conta com o código de convite, crie uma chave e baixe o notebook do Colab.

### Manutenção

Execute na pasta `~/neural`. Se você usa o Caddy, mantenha `--profile https`.

| Tarefa | Comando |
|---|---|
| Ver o log | `docker compose logs -f site` |
| Atualizar | copie o código de novo (passo 1) e repita o passo 3; os dados ficam |
| Senha nova | `docker compose exec site python -m neural.hub reset USUARIO` |
| Cópia dos dados | `docker compose exec site python -c "import sqlite3; sqlite3.connect('/data/neural.db').execute(\"VACUUM INTO '/data/copia.db'\")" && docker compose cp site:/data/copia.db . && docker compose exec site rm /data/copia.db` |

`docker compose down` desliga o site e guarda os dados. **Não use `down -v`**: essa opção apaga as contas
e os treinos.
