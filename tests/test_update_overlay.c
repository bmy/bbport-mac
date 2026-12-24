// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* Issue #397: the game's update (patch) folder over the game's own files — update first, then the
 * game; directories merge; the game's files stay read-only. */
#include "../src/runtime_file.c"
#include <assert.h>
static int32_t guest_errno;
int32_t *runtime_errno(void) { return &guest_errno; }
int32_t runtime_guest_errno(int e) { return e; }
/* Reads into guest memory tell the GPU side (runtime_memory.c); nothing to tell here. */
void runtime_memory_note_write(uintptr_t address, uint64_t size) { (void)address; (void)size; }
void runtime_memory_note_cpu_write(uintptr_t address, uint64_t size) { (void)address; (void)size; }
void runtime_memory_prepare_cpu_write(uintptr_t address, uint64_t size) { (void)address; (void)size; }
uintptr_t runtime_lookup(const RuntimeExport *table,size_t n,const char *name) {
    for (size_t i=0;i<n;++i) if (!strcmp(table[i].name,name)) return (uintptr_t)table[i].function;
    return 0;
}
static void write_file(const char *path,const char *text) {
    FILE *f=fopen(path,"w"); assert(f); assert(fputs(text,f)>=0); assert(!fclose(f));
}
static void read_guest(const char *guest,char *out,size_t size) {
    int fd=(int)do_open(guest,0,0); assert(fd>=3);
    ssize_t n=do_read(fd,out,size-1); assert(n>=0); out[n]=0; assert(!do_close(fd));
}
static int listing_has(const char *entries,int64_t count,const char *name,unsigned char type) {
    int found=0;
    for (int64_t p=0;p<count;) {
        uint16_t length; memcpy(&length,entries+p+4,2); assert(length);
        if (!strcmp(entries+p+8,name)) { assert(entries[p+6]==type); ++found; }
        p+=length;
    }
    return found;
}
static void rm_rf(const char *path) {
    struct stat s;
    if (lstat(path,&s)) return;
    if (S_ISDIR(s.st_mode)) {
        DIR *d=opendir(path); assert(d);
        for (struct dirent *e;(e=readdir(d));) {
            if (!strcmp(e->d_name,".") || !strcmp(e->d_name,"..")) continue;
            char child[1024]; snprintf(child,sizeof(child),"%s/%s",path,e->d_name);
            rm_rf(child);
        }
        closedir(d); rmdir(path);
    } else unlink(path);
}
int main(void) {
    /* The pure resolution: update first, the game's file when the update has none; mount
     * boundaries are component boundaries. */
    char path[256], tiny[2];
    assert(!overlay_path("/app0/a/b","/app0","/base","/upd",0,path,sizeof(path)) && !strcmp(path,"/base/a/b"));
    assert(!overlay_path("/app0/a/b","/app0","/base","/upd",1,path,sizeof(path)) && !strcmp(path,"/upd/a/b"));
    assert(!overlay_path("/app0","/app0","/base","/upd",1,path,sizeof(path)) && !strcmp(path,"/upd"));
    assert(overlay_path("/app01/a","/app0","/base","/upd",1,path,sizeof(path))==ENOENT);
    assert(overlay_path("/other/a","/app0","/base","/upd",1,path,sizeof(path))==ENOENT);
    assert(overlay_path("/app0/x","/app0","/base","/upd",0,tiny,sizeof(tiny))==ENAMETOOLONG);

    char root[]="/tmp/bbport-update-XXXXXX";
    assert(mkdtemp(root));
    char game[512],update[512],user[512],sibling[600],file[1600],content[64];
    snprintf(game,sizeof(game),"%s/game",root);
    snprintf(update,sizeof(update),"%s/update",root);
    snprintf(user,sizeof(user),"%s/user",root);
    snprintf(sibling,sizeof(sibling),"%s-UPDATE",game);
    assert(!mkdir(game,0755) && !mkdir(update,0755));
    snprintf(file,sizeof(file),"%s/sce_sys",game); assert(!mkdir(file,0755));
    snprintf(file,sizeof(file),"%s/sce_sys",update); assert(!mkdir(file,0755));
    snprintf(file,sizeof(file),"%s/dir",game); assert(!mkdir(file,0755));
    snprintf(file,sizeof(file),"%s/dir",update); assert(!mkdir(file,0755));
    snprintf(file,sizeof(file),"%s/shadow.txt",game); write_file(file,"game");
    snprintf(file,sizeof(file),"%s/only-game.txt",game); write_file(file,"game");
    snprintf(file,sizeof(file),"%s/sce_sys/param.sfo",game); write_file(file,"game sfo");
    snprintf(file,sizeof(file),"%s/sce_sys/npbind.dat",game); write_file(file,"np");
    snprintf(file,sizeof(file),"%s/shadow.txt",update); write_file(file,"patch");
    snprintf(file,sizeof(file),"%s/only-update.txt",update); write_file(file,"patch");
    snprintf(file,sizeof(file),"%s/sce_sys/param.sfo",update); write_file(file,"update sfo");
    snprintf(file,sizeof(file),"%s/dir/from-game.txt",game); write_file(file,"game");
    snprintf(file,sizeof(file),"%s/dir/from-update.txt",update); write_file(file,"patch");
    assert(!setenv("BB_UPDATE_DIR",update,1));
    runtime_file_configure(game,user);

    read_guest("/app0/shadow.txt",content,sizeof(content)); assert(!strcmp(content,"patch"));
    read_guest("/hostapp/shadow.txt",content,sizeof(content)); assert(!strcmp(content,"patch"));
    read_guest("/app0/only-game.txt",content,sizeof(content)); assert(!strcmp(content,"game"));
    read_guest("/app0/only-update.txt",content,sizeof(content)); assert(!strcmp(content,"patch"));
    read_guest("/app0/sce_sys/param.sfo",content,sizeof(content)); assert(!strcmp(content,"update sfo"));
    GuestStat info;
    assert(!do_stat("/app0/shadow.txt",&info) && info.size==5);
    assert(do_stat("/app0/missing.txt",&info)==-ENOENT);
    assert(!runtime_file_host_path("/app0/sce_sys/param.sfo",file,sizeof(file)));
    assert(strstr(file,"update/sce_sys/param.sfo"));
    /* A reader of several files of sce_sys (trophies) gets both folders: npbind.dat stays in the
     * game's folder when the update's sce_sys holds only param.sfo. */
    char update_dir[1024], game_dir[1024];
    assert(!runtime_file_host_dirs("/app0/sce_sys",update_dir,sizeof(update_dir),game_dir,sizeof(game_dir)));
    assert(strstr(update_dir,"update/sce_sys") && strstr(game_dir,"game/sce_sys"));
    snprintf(file,sizeof(file),"%s/npbind.dat",game_dir); assert(!access(file,F_OK));
    assert(!runtime_file_host_path("/app0/sce_sys/npbind.dat",file,sizeof(file)));
    assert(strstr(file,"game/sce_sys/npbind.dat"));
    assert(do_access("/app0/shadow.txt",4)==0);
    assert(do_access("/app0/missing.txt",0)==-ENOENT);
    /* Both folders' files, each once; the update's file wins a name the game also has. */
    int dir=(int)do_open("/app0",0x20000,0); assert(dir>=3);
    char entries[4096]; int64_t count=do_getdents(dir,entries,sizeof(entries),NULL); assert(count>0);
    assert(listing_has(entries,count,"shadow.txt",8)==1);
    assert(listing_has(entries,count,"only-game.txt",8)==1);
    assert(listing_has(entries,count,"only-update.txt",8)==1);
    assert(!do_close(dir));
    /* A relative guest path normalizes to /app0 for the merge too. */
    dir=(int)do_open("dir",0x20000,0); assert(dir>=3);
    count=do_getdents(dir,entries,sizeof(entries),NULL); assert(count>0);
    assert(listing_has(entries,count,"from-game.txt",8)==1);
    assert(listing_has(entries,count,"from-update.txt",8)==1);
    assert(!do_close(dir));
    assert(do_open("/app0/shadow.txt",2,0)==-EROFS);
    assert(do_open("/app0/shadow.txt",0x400,0)==-EROFS);

    /* Without BB_UPDATE_DIR: the CUSA03173-UPDATE folder beside the game. */
    runtime_file_unmount("/app0");
    runtime_file_unmount("/hostapp");
    assert(!unsetenv("BB_UPDATE_DIR"));
    assert(!unsetenv("BB_GAME_DIR"));
    assert(!mkdir(sibling,0755));
    snprintf(file,sizeof(file),"%s/auto.txt",sibling); write_file(file,"auto");
    runtime_file_configure(game,user);
    read_guest("/app0/auto.txt",content,sizeof(content)); assert(!strcmp(content,"auto"));
    read_guest("/app0/shadow.txt",content,sizeof(content)); assert(!strcmp(content,"game"));

    /* run.py may pass a mod overlay as app0: the folder the user chose (BB_GAME_DIR) is where the
     * update folder is looked for. */
    runtime_file_unmount("/app0");
    runtime_file_unmount("/hostapp");
    char chosen[512],chosen_update[600];
    snprintf(chosen,sizeof(chosen),"%s/chosen",root);
    snprintf(chosen_update,sizeof(chosen_update),"%s-UPDATE",chosen);
    assert(!mkdir(chosen,0755) && !mkdir(chosen_update,0755));
    snprintf(file,sizeof(file),"%s/picked.txt",chosen_update); write_file(file,"chosen");
    assert(!setenv("BB_GAME_DIR",chosen,1));
    runtime_file_configure(game,user);
    read_guest("/app0/picked.txt",content,sizeof(content)); assert(!strcmp(content,"chosen"));

    rm_rf(root);
    puts("Update overlay: update first, game fallback, merged listing, read-only files, autodiscovery PASS");
    return 0;
}
