## Resumo geral
* O episódio do *Dicionário do Programador* (Código Fonte TV) apresenta o **Git**, definido como um sistema de controle de versão distribuído criado por **Linus Torvalds** (também criador do Linux) para registrar alterações em código-fonte e evitar sobrescritas comuns em fluxos manuais como FTP.
* O vídeo contrasta a arquitetura distribuída do Git com sistemas centralizados (como SVN e CVS), explica o fluxo de trabalho baseado em *branches*, *commits*, *merge* e *pull requests*, revisa os principais comandos do dia a dia e diferencia Git de plataformas de hospedagem como GitHub, GitLab e BitBucket.

## Principais tópicos
* **Origem e propósito do Git:** Linus Torvalds criou o Git após ficar insatisfeito com mudanças na licença do **BitKeeper**, ferramenta usada no desenvolvimento do kernel Linux. O Git permite que várias pessoas alterem arquivos simultaneamente sem sobrescrever o trabalho umas das outras e facilita reverter versões com problema.
* **Arquitetura distribuída vs. centralizada:** Sistemas centralizados como **SVN** e **CVS** dependem de um repositório central, sofrem queda de performance com muitas equipes e exigem conexão online constante. No Git, cada contribuidor tem uma cópia completa e funcional do repositório localmente, permitindo trabalhar offline. O vídeo cita ainda alternativas distribuídas menos populares, como **Mercurial** e **Bazaar**.
* **Fluxo de trabalho com branches e pull requests:** O desenvolvimento em paralelo usa *branches* (ramificações independentes) a partir da *branch* principal (*master*). O fluxo típico envolve clonar o repositório remoto, criar uma *branch* para a nova funcionalidade, registrar alterações em *commits* com descrições objetivas, enviar ao remoto e integrar via *merge* ou *pull request* (comum em projetos *open source* para solicitar a inclusão das mudanças ao mantenedor).
* **Comandos essenciais do Git:**
  * `init`: inicializa um repositório vazio ou reinicializa um existente.
  * `clone`: copia um repositório remoto para a máquina local.
  * `add`: envia arquivos para a *stage area* para integrarem o próximo *commit*.
  * `commit`: registra os arquivos da *stage area* no repositório local com nome e descrição.
  * `pull`: busca e integra alterações do repositório remoto para o local (podendo exigir resolução manual de conflitos).
  * `push`: envia alterações do repositório local para o remoto.
  * `merge`: mescla *commits* e *branches* na *branch* atual.
  * `log`: exibe o histórico de *commits* (geral ou específico).
* **Git vs. GitHub e outras plataformas:** Git é o sistema de controle de versão; **GitHub** é uma plataforma de hospedagem de repositórios Git remotos que também atua como rede social para desenvolvedores debaterem projetos. Alternativas citadas incluem **GitLab** e **BitBucket**.

## Momentos importantes
* **Motivação histórica (BitKeeper):** A troca de licença do BitKeeper impulsionou Linus Torvalds a construir o próprio sistema de versionamento para o Linux, gerando um divisor de águas para a comunidade *open source*.
* **Exemplo prático do canal:** Os apresentadores mencionam o repositório de um **jogo da velha em JavaScript** desenvolvido no quadro *Mão no Código* e publicado no GitHub do canal para exemplificar `clone` e contribuições abertas.
* **Parceria promocional:** O vídeo inclui um anúncio da **HostGator** oferecendo 50% de desconto via link/cupom na descrição e divulgando vagas abertas.

## Conclusões ou mensagens finais
* Dominar Git tornou-se praticamente obrigatório para vagas em desenvolvimento de software e essencial para qualquer colaboração em equipe.
* O Git desempenha papel central na evolução da tecnologia e do ecossistema *open source* (linguagens e frameworks), viabilizando contribuições simultâneas de forma segura e eficiente.
